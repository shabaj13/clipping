"""Unit tests for the automated clipping pipeline."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.ai_client import generate_ai_text
from src.app import GenerationJob, _parse_custom_segments, delete_local_clip, get_clips_analytics, get_default_settings, get_watchlist, list_generated_clips
from src.config import CreatorConfig, Settings
from src.editor import _build_filter_complex, _detect_video_encoder, _escape_drawtext, _render_hook_png, _wrap_caption, build_ffmpeg_render_cmd, render_clip, slice_ass_subtitles, slice_srt_subtitles
from src.highlights import HighlightSegment, _compact_transcript_for_ai, parse_custom_timestamps, select_highlights
from src.monitor import DownloadedVideo, download_video_segments, is_eligible_video, rank_trending_entries
from src.transcribe import write_karaoke_ass
from src.uploader import build_clip_metadata, build_hook_caption, build_reach_tags, build_upload_body, generate_clip_hook_title


class PipelineTests(unittest.TestCase):
    """Core logic tests that do not require network or YouTube credentials."""

    def setUp(self) -> None:
        self.settings = Settings()
        self.creator = CreatorConfig(
            name="Test Creator",
            channel_url="https://www.youtube.com/@test/videos",
            enabled=True,
            require_creative_commons=True,
            max_clips_per_video=2,
        )

    def test_requires_creative_commons_when_configured(self) -> None:
        ok, reason = is_eligible_video(
            {"duration": 600, "is_live": False, "license": "Standard YouTube License"},
            self.creator,
            self.settings,
        )
        self.assertFalse(ok)
        self.assertIn("Creative Commons", reason)

        ok, _ = is_eligible_video(
            {"duration": 600, "is_live": False, "license": "Creative Commons Attribution license (reuse allowed)"},
            self.creator,
            self.settings,
        )
        self.assertTrue(ok)

    def test_skips_live_and_short_videos(self) -> None:
        ok, _ = is_eligible_video({"duration": 600, "is_live": True}, self.creator, self.settings)
        self.assertFalse(ok)
        ok, _ = is_eligible_video({"duration": 45, "is_live": False}, self.creator, self.settings)
        self.assertFalse(ok)

    def test_heatmap_highlight_selection(self) -> None:
        video = DownloadedVideo(
            video_id="abc123",
            title="Test Video",
            webpage_url="https://www.youtube.com/watch?v=abc123",
            duration=300.0,
            creator=self.creator,
            video_path=Path("dummy.mp4"),
            subtitle_path=None,
            heatmap=[
                {"start_time": 40.0, "end_time": 50.0, "value": 0.95},
                {"start_time": 180.0, "end_time": 190.0, "value": 0.85},
                {"start_time": 45.0, "end_time": 55.0, "value": 0.90},
            ],
        )
        segs = select_highlights(video, self.settings)
        self.assertEqual(len(segs), 2)
        self.assertLess(segs[0].end, segs[1].start)

    def test_slice_srt_subtitles(self) -> None:
        srt_content = (
            "1\n00:00:05,000 --> 00:00:08,000\nToo early\n\n"
            "2\n00:00:25,000 --> 00:00:30,000\nInside clip\n\n"
            "3\n00:01:20,000 --> 00:01:25,000\nToo late\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.srt"
            dst = Path(tmp) / "out.srt"
            src.write_text(srt_content, encoding="utf-8")
            ok = slice_srt_subtitles(src, 20.0, 50.0, dst)
            self.assertTrue(ok)
            out = dst.read_text(encoding="utf-8")
            self.assertIn("Inside clip", out)
            self.assertNotIn("Too early", out)
            self.assertIn("00:00:05,000 --> 00:00:10,000", out)

    def test_rank_trending_entries_filters_shorts_and_sorts_by_views(self) -> None:
        entries = [
            {"id": "short1", "url": "https://www.youtube.com/shorts/short1", "view_count": 999999},
            {"id": "vid1", "view_count": 50000, "channel": "Creator A"},
            {"id": "vid2", "view_count": 250000, "channel": "Creator B"},
            {"id": "vid2", "view_count": 250000, "channel": "Creator B"},
        ]
        ranked = rank_trending_entries(entries, max_videos=2)
        self.assertEqual([r["id"] for r in ranked], ["vid2", "vid1"])

    def test_skips_old_videos_when_max_age_set(self) -> None:
        creator = CreatorConfig(
            name="Gamer",
            channel_url="https://www.youtube.com/@gamer",
            require_creative_commons=False,
        )
        ok, reason = is_eligible_video(
            {"duration": 600, "is_live": False, "upload_date": "20200101"},
            creator,
            self.settings,
        )
        self.assertFalse(ok)
        self.assertIn("older than", reason)
        ok_forced, _ = is_eligible_video(
            {"duration": 600, "is_live": False, "upload_date": "20200101"},
            creator,
            self.settings,
            ignore_age=True,
        )
        self.assertTrue(ok_forced)

    def test_hook_caption_and_drawtext_escaping(self) -> None:
        hook = build_hook_caption("Insane 1v4 Clutch in BGMI!! [Live] | Jonathan Gaming #bgmi")
        self.assertEqual(hook, "INSANE 1V4 CLUTCH IN BGMI!!")
        wrapped = _wrap_caption(hook, max_chars=16)
        self.assertIn("\n", wrapped)
        escaped = _escape_drawtext("100%: A's\\B")
        self.assertEqual(escaped, "100\\%\\: A\\'s\\\\B")

    def test_scheduled_upload_body_forces_private_with_publish_at(self) -> None:
        scheduled = build_upload_body(
            title="Test Short",
            description="Desc",
            tags=["Shorts"],
            category_id="20",
            privacy_status="public",
            publish_at="2026-11-27T12:00:00Z",
        )
        self.assertEqual(scheduled["status"]["privacyStatus"], "private")
        self.assertEqual(scheduled["status"]["publishAt"], "2026-11-27T12:00:00Z")

        immediate = build_upload_body(
            title="Test Short",
            description="Desc",
            tags=["Shorts"],
            category_id="20",
            privacy_status="public",
            publish_at=None,
        )
        self.assertEqual(immediate["status"]["privacyStatus"], "public")
        self.assertNotIn("publishAt", immediate["status"])

    def test_build_reach_tags_includes_game_keywords(self) -> None:
        tags = build_reach_tags("Insane BGMI Clutch & GTA 5 Funny Moments", "TestGamer")
        self.assertIn("BGMIClutch", tags)
        self.assertIn("GTA5", tags)
        self.assertIn("IndianGaming", tags)
        self.assertIn("TestGamer", tags)
        self.assertLessEqual(sum(len(t) + 1 for t in tags), 480)

    def test_delete_local_clip_removes_clip_and_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "output" / "vid123"
            dl_dir = root / "downloads" / "vid123"
            out_dir.mkdir(parents=True)
            dl_dir.mkdir(parents=True)

            (out_dir / "vid123_clip_1.mp4").write_bytes(b"mp4")
            (out_dir / "vid123_clip_1.json").write_text("{}", encoding="utf-8")
            (dl_dir / "vid123.mp4").write_bytes(b"source")

            settings = Settings(output_dir=root / "output", downloads_dir=root / "downloads")
            res = delete_local_clip("vid123/vid123_clip_1.mp4", delete_source=True, settings=settings)

            self.assertTrue(res["source_deleted"])
            self.assertFalse(out_dir.exists())
            self.assertFalse(dl_dir.exists())

    def test_slice_ass_subtitles_deduplicates_and_fixes_bottom_layout(self) -> None:
        vtt_content = (
            "1\n00:00:21,000 --> 00:00:25,000\nhello guys welcome\n\n"
            "2\n00:00:22,500 --> 00:00:27,000\nhello guys welcome to the stream today\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.vtt"
            dst = Path(tmp) / "out.ass"
            src.write_text(vtt_content, encoding="utf-8")
            ok = slice_ass_subtitles(src, 20.0, 40.0, dst)
            self.assertTrue(ok)
            out = dst.read_text(encoding="utf-8")
            self.assertIn("PlayResX: 1080", out)
            self.assertIn("PlayResY: 1920", out)
            self.assertIn("TO THE STREAM TODAY", out)

    def test_write_karaoke_ass_and_webcam_top_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "karaoke.ass"
            ok = write_karaoke_ass(
                [("insane", 0.2, 0.6), ("clutch", 0.6, 1.1), ("bro", 1.1, 1.5)],
                dst,
            )
            self.assertTrue(ok)
            content = dst.read_text(encoding="utf-8")
            self.assertIn("PlayResX: 1080", content)
            self.assertIn("{\\kf", content)
            self.assertIn("INSANE", content)

        fc = _build_filter_complex("webcam_top", "karaoke.ass", "hook.txt", webcam_corner="top_right")
        self.assertIn("vstack=inputs=2", fc)
        self.assertIn("iw*0.74:0", fc)
        self.assertIn("textfile=hook.txt", fc)
        self.assertIn("ass=karaoke.ass", fc)

    def test_build_ffmpeg_render_cmd_for_dual_http_stream(self) -> None:
        video = DownloadedVideo(
            video_id="stream1",
            title="Stream Test",
            webpage_url="https://www.youtube.com/watch?v=stream1",
            duration=300.0,
            creator=self.creator,
            video_path=None,
            subtitle_path=None,
            heatmap=[],
            stream_url="https://example.com/video.mp4",
            audio_stream_url="https://example.com/audio.m4a",
        )
        cmd = build_ffmpeg_render_cmd(video, 45.0, 30.0, "[0:v]null[vout]", "out.mp4")
        self.assertIn("-reconnect", cmd)
        self.assertIn("https://example.com/video.mp4", cmd)
        self.assertIn("https://example.com/audio.m4a", cmd)
        self.assertIn("1:a?", cmd)

    def test_generation_job_cancel_and_elapsed_time(self) -> None:
        job = GenerationJob(job_id="job1")
        self.assertGreaterEqual(job.elapsed_seconds(), 0.0)
        job.cancel_event.set()
        self.assertTrue(job.cancel_event.is_set())
        job.finished_at = job.started_at + 12.34
        self.assertEqual(job.elapsed_seconds(), 12.3)

    def test_build_ffmpeg_render_cmd_mixes_low_volume_music(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bgm = Path(tmp) / "ncs_track.mp3"
            bgm.write_bytes(b"mp3")
            video = DownloadedVideo(
                video_id="v1",
                title="Music Test",
                webpage_url="",
                duration=120.0,
                creator=self.creator,
                video_path=Path(tmp) / "in.mp4",
                subtitle_path=None,
                heatmap=[],
            )
            cmd = build_ffmpeg_render_cmd(
                video,
                10.0,
                30.0,
                "[0:v]null[vout]",
                "out.mp4",
                music_path=bgm,
                music_volume=0.12,
            )
            self.assertIn("-stream_loop", cmd)
            fc = cmd[cmd.index("-filter_complex") + 1]
            self.assertIn("volume=0.12", fc)
            self.assertIn("amix=inputs=2:duration=first:dropout_transition=2:normalize=0", fc)

    def test_render_clip_uses_segment_sources_local_offset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seg_path = root / "v1_seg_1.mp4"
            seg_path.write_bytes(b"mp4")
            srt_path = root / "v1.en.srt"
            srt_path.write_text("1\n00:02:02,000 --> 00:02:05,000\nClutch play!\n", encoding="utf-8")

            settings = Settings(output_dir=root / "out", music_dir=root / "music", music_enabled=False)
            video = DownloadedVideo(
                video_id="v1",
                title="Segment Offset Test",
                webpage_url="",
                duration=600.0,
                creator=self.creator,
                video_path=None,
                subtitle_path=srt_path,
                heatmap=[],
                segment_sources={1: (seg_path, 3.0)},
            )
            seg = HighlightSegment(start=120.0, end=165.0, score=0.9, reason="test")
            captured: list[list[str]] = []

            class FakeProc:
                returncode = 0

                def poll(self):
                    return 0

            def fake_popen(cmd, **kwargs):
                captured.append(cmd)
                return FakeProc()

            with patch("src.editor._detect_leading_silence", return_value=0.0), patch(
                "src.editor.subprocess.Popen", side_effect=fake_popen
            ):
                render_clip(video, seg, 1, settings)

            self.assertEqual(len(captured), 1)
            cmd = captured[0]
            self.assertEqual(cmd[cmd.index("-ss") + 1], "3.0")
            self.assertEqual(cmd[cmd.index("-i") + 1], str(seg_path))
            ass_file = root / "out" / "v1" / "v1_clip_1.ass"
            self.assertTrue(ass_file.exists())
            self.assertIn("CLUTCH PLAY!", ass_file.read_text(encoding="utf-8"))

    def test_generate_clip_hook_title_uses_clip_captions(self) -> None:
        transcript = "Okay we are looting. Bro no way he just hit an insane 1v4 clutch! Let's go."
        hook = generate_clip_hook_title(transcript, "Full 2 Hour Stream Title")
        self.assertIn("CLUTCH", hook)
        self.assertNotIn("FULL 2 HOUR", hook)

        fallback = generate_clip_hook_title("", "Full Stream | Episode 4")
        self.assertEqual(fallback, "FULL STREAM")

        meta = build_clip_metadata(
            DownloadedVideo(
                video_id="v1",
                title="Full Stream BGMI",
                webpage_url="https://youtu.be/v1",
                duration=300.0,
                creator=self.creator,
                video_path=None,
                subtitle_path=None,
                heatmap=[],
            ),
            2,
            hook_title=hook,
        )
        self.assertIn("Clutch", meta["title"])
        self.assertIn("#pubgmobile #bgmi", meta["title"])
        self.assertNotIn("Test Creator", meta["title"])
        self.assertNotIn("(Part 2)", meta["title"])

    def test_subtitle_peak_highlight_selection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            srt = Path(tmp) / "subs.en.srt"
            srt.write_text(
                "1\n00:00:10,000 --> 00:00:15,000\nwalking around looting\n\n"
                "2\n00:02:00,000 --> 00:02:05,000\nOMG insane 1v4 clutch! Bro what was that!\n",
                encoding="utf-8",
            )
            video = DownloadedVideo(
                video_id="v2",
                title="BGMI Ranked",
                webpage_url="",
                duration=300.0,
                creator=self.creator,
                video_path=None,
                subtitle_path=srt,
                heatmap=[],
            )
            segs = select_highlights(video, self.settings)
            self.assertTrue(any(115.0 <= s.start <= 125.0 for s in segs))
            self.assertEqual(segs[0].reason, "speech_peak")

    def test_compact_transcript_for_ai_deduplicates_and_keeps_timestamps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vtt = Path(tmp) / "hi.vtt"
            vtt.write_text(
                "1\n00:00:10,000 --> 00:00:12,000\nbro watch\n\n"
                "2\n00:00:12,000 --> 00:00:15,000\nbro watch this insane clutch\n",
                encoding="utf-8",
            )
            compact = _compact_transcript_for_ai(vtt)
            self.assertIn("[10s] bro watch", compact)
            self.assertIn("[12s] this insane clutch", compact)

    def test_comment_timestamp_highlight_selection(self) -> None:
        video = DownloadedVideo(
            video_id="live1",
            title="Watchparty",
            webpage_url="",
            duration=19560.0,
            creator=self.creator,
            video_path=None,
            subtitle_path=None,
            heatmap=[],
            comments=[
                {"text": "Nice stream", "like_count": 50},
                {"text": '3:11:58 Casters Also Hear Snax Bhau Voice "Absolutely I Agree"', "like_count": 12},
            ],
        )
        segs = select_highlights(video, self.settings)
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0].reason, "comment_timestamp")
        # Window starts 7s before 3:11:58 (11518s) and spans 35-50s.
        self.assertAlmostEqual(segs[0].start, 11511.0, delta=0.5)
        self.assertGreaterEqual(segs[0].end - segs[0].start, 35.0)
        self.assertLessEqual(segs[0].end - segs[0].start, 50.0)
        self.assertIn("CASTERS", segs[0].hook)

    def test_parse_custom_timestamps_single_and_range(self) -> None:
        segs = parse_custom_timestamps("3:11:58, 12:30-13:15", duration=19560.0, target_len=42.0)
        self.assertEqual(len(segs), 2)
        self.assertAlmostEqual(segs[0].start, 11511.0, delta=0.5)
        self.assertAlmostEqual(segs[0].end, 11553.0, delta=0.5)
        self.assertEqual(segs[1].start, 750.0)
        self.assertEqual(segs[1].end, 795.0)

    def test_black_bar_layout_uses_pad_and_white_shadow_title(self) -> None:
        fc = _build_filter_complex("black_bar", "caps.ass", "hook.txt", title_png_idx=1, watermark="@jango_playz")
        self.assertIn("pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black", fc)
        self.assertIn("[1:v]overlay=(W-w)/2:130", fc)
        self.assertIn("@jango_playz", fc)

        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "hook.png"
            ok = _render_hook_png("NSR vs Aurora 😂💀", png)
            self.assertTrue(ok)
            self.assertTrue(png.exists())
            self.assertGreater(png.stat().st_size, 500)

    def test_hardware_encoder_and_studio_endpoints(self) -> None:
        enc = _detect_video_encoder()
        self.assertIn("-c:v", enc)
        defaults = get_default_settings()
        self.assertIn("channel_watermark", defaults)
        self.assertIn("clip_min_seconds", defaults)
        wl = get_watchlist()
        self.assertIn("creators", wl)
        self.assertIn("clips", list_generated_clips())
        self.assertIn("stats", get_clips_analytics())

    def test_leading_hyphen_video_id_is_escaped_for_ffmpeg(self) -> None:
        video = DownloadedVideo(
            video_id="-OnOZrJqXb8",
            title="Hyphen ID",
            webpage_url="",
            duration=120.0,
            creator=self.creator,
            video_path=Path("D:/clipping/downloads/-OnOZrJqXb8/-OnOZrJqXb8_seg_1.mp4"),
            subtitle_path=None,
            heatmap=[],
        )
        cmd = build_ffmpeg_render_cmd(
            video, 3.0, 42.0, "[0:v]null[vout]", "-OnOZrJqXb8_clip_1.mp4", title_png_name="-OnOZrJqXb8_hook.png"
        )
        self.assertEqual(cmd[-1], "./-OnOZrJqXb8_clip_1.mp4")
        self.assertIn("./-OnOZrJqXb8_hook.png", cmd)

    def test_render_clip_summarizes_captions_over_generic_hook(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seg_path = root / "v3_seg_1.mp4"
            seg_path.write_bytes(b"mp4")
            srt_path = root / "v3.en.srt"
            srt_path.write_text(
                "1\n00:00:05,000 --> 00:00:09,000\nBro no way he just clutched a 1v4 with one HP!\n",
                encoding="utf-8",
            )
            settings = Settings(output_dir=root / "out", music_dir=root / "music", music_enabled=False, layout_mode="black_bar")
            video = DownloadedVideo(
                video_id="v3",
                title="Generic Full Stream",
                webpage_url="",
                duration=120.0,
                creator=self.creator,
                video_path=seg_path,
                subtitle_path=srt_path,
                heatmap=[],
            )
            seg = HighlightSegment(start=4.0, end=24.0, score=1.0, reason="comment_timestamp", hook="OLD COMMENT HOOK")

            class FakeProc:
                returncode = 0
                def poll(self):
                    return 0

            with patch("src.editor._detect_leading_silence", return_value=0.0), patch(
                "src.editor.subprocess.Popen", return_value=FakeProc()
            ):
                render_clip(video, seg, 1, settings)

            hook_txt = (root / "out" / "v3" / "v3_clip_1_hook.txt").read_text(encoding="utf-8")
            self.assertIn("Clutched", hook_txt)
            self.assertNotIn("OLD COMMENT HOOK", hook_txt)

    def test_parse_custom_segments_for_manual_clip_queue(self) -> None:
        segs = _parse_custom_segments(
            [
                {"start": 10.0, "end": 52.0, "hook": "Clip One"},
                {"start": 120.0, "end": 165.0, "hook": ""},
                {"start": 200.0, "end": 201.0},  # too short (<3s), skipped
            ],
            duration=300.0,
        )
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0].start, 10.0)
        self.assertEqual(segs[0].end, 52.0)
        self.assertEqual(segs[0].hook, "Clip One")
        self.assertEqual(segs[1].reason, "manual")

        multi = _parse_custom_segments(
            [{"parts": [{"start": 10.0, "end": 20.0}, {"start": 60.0, "end": 75.0}], "hook": "Multi Cut"}],
            duration=300.0,
        )
        self.assertEqual(len(multi), 1)
        self.assertEqual(multi[0].parts, [(10.0, 20.0), (60.0, 75.0)])
        self.assertEqual(multi[0].end - multi[0].start, 25.0)
        self.assertEqual(multi[0].hook, "Multi Cut")

        fc_custom = _build_filter_complex("webcam_top", None, None, webcam_corner="custom:5,60,25,35")
        self.assertIn("crop=iw*0.250:ih*0.350:iw*0.050:ih*0.600", fc_custom)

    def test_download_video_segments_downloads_and_stitches_multi_parts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(downloads_dir=root / "dl")
            video = DownloadedVideo(
                video_id="vidm",
                title="Multi",
                webpage_url="https://youtu.be/vidm",
                duration=300.0,
                creator=self.creator,
                video_path=None,
                subtitle_path=None,
                heatmap=[],
            )
            dl_calls: list[str] = []

            def fake_extract(url, opts, download=True):
                out_p = Path(opts["outtmpl"].replace("%(ext)s", "mp4"))
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_bytes(b"part")
                dl_calls.append(out_p.name)
                return {}

            with patch("src.monitor._extract_with_fallback", side_effect=fake_extract), patch(
                "src.monitor._concat_mp4_parts"
            ) as mock_concat:
                mock_concat.side_effect = lambda parts, dest: dest.write_bytes(b"merged")
                res = download_video_segments(video, [[(10.0, 20.0), (60.0, 75.0)]], settings)

            self.assertEqual(len(dl_calls), 2)
            self.assertEqual(dl_calls, ["vidm_seg_1_p1.mp4", "vidm_seg_1_p2.mp4"])
            mock_concat.assert_called_once()
            self.assertEqual(res[1][1], 0.0)
            self.assertTrue(res[1][0].exists())

    def test_ollama_ai_client_and_face_track_layout(self) -> None:
        class FakeResp:
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
            def read(self):
                return b'{"response": "INSANE CLUTCH MOMENT"}'

        s = Settings(ollama_model="llama3.2")
        with patch("urllib.request.urlopen", return_value=FakeResp()):
            out = generate_ai_text("Summarize", s)
        self.assertEqual(out, "INSANE CLUTCH MOMENT")

        fc = _build_filter_complex("face_track", None, None, face_cx=0.25)
        self.assertIn("iw*0.250-540", fc)


if __name__ == "__main__":
    unittest.main()
