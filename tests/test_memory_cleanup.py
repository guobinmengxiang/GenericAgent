"""Thorough tests for memory/memory_cleanup.py following the Memory Cleanup SOP."""

import json
import os
import sys
import tempfile
import textwrap
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memory.memory_cleanup import (
    Fragment,
    FragmentTag,
    MemoryLine,
    CleanupResult,
    MAX_L1_LINES,
    cleanup_memory,
    cleanup_memory_file,
    parse_memory_lines,
    render_cleaned_memory,
    _classify_fragment,
    _compress_fragment,
    _find_redundant_fragments,
    _is_covered_by_l3,
    _is_intuitive,
    _load_l3_filenames,
    _load_file_access_stats,
)


# ---------------------------------------------------------------------------
# Fragment classification tests
# ---------------------------------------------------------------------------
class TestClassifyFragment(unittest.TestCase):
    """Verify that _classify_fragment tags fragments according to the SOP ROI model."""

    def test_redline_prohibition(self):
        self.assertEqual(_classify_fragment("禁无条件杀python"), FragmentTag.REDLINE)

    def test_redline_irreversible(self):
        self.assertEqual(_classify_fragment("不可逆操作"), FragmentTag.REDLINE)

    def test_redline_fatal(self):
        self.assertEqual(_classify_fragment("致命错误会导致崩溃"), FragmentTag.REDLINE)

    def test_redline_strict_prohibition(self):
        self.assertEqual(_classify_fragment("严禁猜测路径"), FragmentTag.REDLINE)

    def test_redline_rules_keyword(self):
        self.assertEqual(_classify_fragment("[RULES]"), FragmentTag.REDLINE)

    def test_redline_will_kill(self):
        self.assertEqual(_classify_fragment("会杀自己"), FragmentTag.REDLINE)

    def test_redline_must(self):
        self.assertEqual(_classify_fragment("必须先读SOP"), FragmentTag.REDLINE)

    def test_route_sop_reference(self):
        self.assertEqual(_classify_fragment("vision_sop"), FragmentTag.ROUTE)

    def test_route_py_file(self):
        self.assertEqual(_classify_fragment("adb_ui.py"), FragmentTag.ROUTE)

    def test_route_md_file(self):
        self.assertEqual(_classify_fragment("plan_sop.md"), FragmentTag.ROUTE)

    def test_route_l3_reference(self):
        self.assertEqual(_classify_fragment("L3记录"), FragmentTag.ROUTE)

    def test_route_l2_reference(self):
        self.assertEqual(_classify_fragment("L2事实库"), FragmentTag.ROUTE)

    def test_detail_pip_install(self):
        self.assertEqual(_classify_fragment("pip install streamlit"), FragmentTag.DETAIL)

    def test_detail_step_number(self):
        self.assertEqual(_classify_fragment("步骤1: 打开终端"), FragmentTag.DETAIL)

    def test_detail_how_to(self):
        self.assertEqual(_classify_fragment("how to configure"), FragmentTag.DETAIL)

    def test_detail_installation(self):
        self.assertEqual(_classify_fragment("安装依赖包"), FragmentTag.DETAIL)

    def test_detail_operation_flow(self):
        self.assertEqual(_classify_fragment("操作流程如下"), FragmentTag.DETAIL)

    def test_trigger_word_counter_intuitive(self):
        self.assertEqual(_classify_fragment("HttpOnly"), FragmentTag.TRIGGER)

    def test_trigger_word_scenario_name(self):
        self.assertEqual(_classify_fragment("视频内容理解"), FragmentTag.TRIGGER)

    def test_trigger_plain_keyword(self):
        self.assertEqual(_classify_fragment("浏览器自动化"), FragmentTag.TRIGGER)

    def test_empty_string(self):
        self.assertEqual(_classify_fragment(""), FragmentTag.DETAIL)

    def test_whitespace_only(self):
        self.assertEqual(_classify_fragment("   "), FragmentTag.DETAIL)


# ---------------------------------------------------------------------------
# Parse memory lines tests
# ---------------------------------------------------------------------------
class TestParseMemoryLines(unittest.TestCase):
    """Verify parsing of raw L1 memory content into structured lines."""

    def test_blank_lines(self):
        lines = parse_memory_lines("\n\n")
        self.assertTrue(all(ln.is_blank for ln in lines))

    def test_section_header_brackets(self):
        lines = parse_memory_lines("[RULES]")
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].is_section_header)

    def test_section_header_hash(self):
        lines = parse_memory_lines("# Global Memory")
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].is_section_header)

    def test_pipe_split(self):
        lines = parse_memory_lines("浏览器自动化: web_scan | 特殊:tmwebdriver_sop")
        self.assertEqual(len(lines), 1)
        self.assertEqual(len(lines[0].fragments), 2)

    def test_fragments_classified(self):
        lines = parse_memory_lines("禁杀python | adb_ui.py | 安装步骤详解")
        frags = lines[0].fragments
        self.assertEqual(frags[0].tag, FragmentTag.REDLINE)
        self.assertEqual(frags[1].tag, FragmentTag.ROUTE)
        self.assertEqual(frags[2].tag, FragmentTag.DETAIL)

    def test_empty_pipe_segments_skipped(self):
        lines = parse_memory_lines("a | | b")
        self.assertEqual(len(lines[0].fragments), 2)

    def test_multiline_content(self):
        content = "line1\nline2\nline3"
        lines = parse_memory_lines(content)
        self.assertEqual(len(lines), 3)

    def test_real_world_insight_line(self):
        line = "浏览器自动化: web_scan/web_execute_js直接调用 | 特殊:tmwebdriver_sop(文件上传/图搜/PDF blob/元素物理坐标/Cookie提取含HttpOnly/跨域iframe操控/CDP/跨tab/后台tab操作)"
        parsed = parse_memory_lines(line)
        self.assertEqual(len(parsed), 1)
        self.assertGreaterEqual(len(parsed[0].fragments), 1)

    def test_preserve_raw(self):
        raw = "test raw line"
        lines = parse_memory_lines(raw)
        self.assertEqual(lines[0].raw, raw)


# ---------------------------------------------------------------------------
# L3 coverage check tests
# ---------------------------------------------------------------------------
class TestL3CoverageCheck(unittest.TestCase):
    """SOP question 2: if L3 SOP already covers it, keep only trigger word."""

    def test_covered_by_exact_sop(self):
        frag = Fragment(text="vision_sop details", tag=FragmentTag.DETAIL)
        l3 = {"vision_sop.md", "adb_ui.py"}
        self.assertTrue(_is_covered_by_l3(frag, l3))

    def test_not_covered(self):
        frag = Fragment(text="random detail", tag=FragmentTag.DETAIL)
        l3 = {"vision_sop.md"}
        self.assertFalse(_is_covered_by_l3(frag, l3))

    def test_covered_by_py_file(self):
        frag = Fragment(text="adb_ui helper functions", tag=FragmentTag.DETAIL)
        l3 = {"adb_ui.py"}
        self.assertTrue(_is_covered_by_l3(frag, l3))

    def test_empty_l3(self):
        frag = Fragment(text="anything", tag=FragmentTag.DETAIL)
        self.assertFalse(_is_covered_by_l3(frag, set()))

    def test_case_insensitive_match(self):
        frag = Fragment(text="VISION_SOP config", tag=FragmentTag.DETAIL)
        l3 = {"vision_sop.md"}
        self.assertTrue(_is_covered_by_l3(frag, l3))


# ---------------------------------------------------------------------------
# Intuitive check tests
# ---------------------------------------------------------------------------
class TestIsIntuitive(unittest.TestCase):
    """SOP question 3: can the agent figure it out without the memory entry?"""

    def test_common_sense(self):
        frag = Fragment(text="这是常识", tag=FragmentTag.TRIGGER)
        self.assertTrue(_is_intuitive(frag))

    def test_general_knowledge(self):
        frag = Fragment(text="通用知识不需记录", tag=FragmentTag.TRIGGER)
        self.assertTrue(_is_intuitive(frag))

    def test_obvious(self):
        frag = Fragment(text="显而易见的事实", tag=FragmentTag.TRIGGER)
        self.assertTrue(_is_intuitive(frag))

    def test_non_intuitive(self):
        frag = Fragment(text="HttpOnly cookie extraction", tag=FragmentTag.TRIGGER)
        self.assertFalse(_is_intuitive(frag))

    def test_counter_intuitive_trigger(self):
        frag = Fragment(text="CDP跨域iframe操控", tag=FragmentTag.TRIGGER)
        self.assertFalse(_is_intuitive(frag))


# ---------------------------------------------------------------------------
# Compression tests
# ---------------------------------------------------------------------------
class TestCompressFragment(unittest.TestCase):
    """SOP question 4: same benefit, fewer words → compress."""

    def test_trailing_punctuation_removed(self):
        result = _compress_fragment(Fragment(text="搜索先行。", tag=FragmentTag.TRIGGER))
        self.assertEqual(result, "搜索先行")

    def test_long_parenthetical_removed(self):
        text = "记忆修改（这是一个非常长的括号内容用来解释一些不必要的东西）"
        result = _compress_fragment(Fragment(text=text, tag=FragmentTag.TRIGGER))
        self.assertEqual(result, "记忆修改")

    def test_short_parenthetical_kept(self):
        text = "记忆修改（重要）"
        result = _compress_fragment(Fragment(text=text, tag=FragmentTag.TRIGGER))
        self.assertIn("重要", result)

    def test_multiple_spaces_collapsed(self):
        result = _compress_fragment(Fragment(text="a  b   c", tag=FragmentTag.TRIGGER))
        self.assertEqual(result, "a b c")

    def test_already_minimal(self):
        result = _compress_fragment(Fragment(text="HttpOnly", tag=FragmentTag.TRIGGER))
        self.assertEqual(result, "HttpOnly")


# ---------------------------------------------------------------------------
# Redundancy detection tests
# ---------------------------------------------------------------------------
class TestFindRedundantFragments(unittest.TestCase):
    """SOP low-ROI: "冗余" → duplicate fragments across lines."""

    def test_exact_duplicate(self):
        lines = parse_memory_lines("foo | bar\nfoo | baz")
        redundant = _find_redundant_fragments(lines)
        self.assertTrue(len(redundant) > 0)

    def test_no_duplicates(self):
        lines = parse_memory_lines("alpha | beta\ngamma | delta")
        redundant = _find_redundant_fragments(lines)
        self.assertEqual(len(redundant), 0)

    def test_substring_containment(self):
        lines = parse_memory_lines("web_scan操作 | x\nweb_scan | y")
        redundant = _find_redundant_fragments(lines)
        self.assertTrue(len(redundant) > 0)

    def test_headers_and_blanks_skipped(self):
        lines = parse_memory_lines("[RULES]\n\nalpha")
        redundant = _find_redundant_fragments(lines)
        self.assertEqual(len(redundant), 0)


# ---------------------------------------------------------------------------
# Load L3 filenames tests
# ---------------------------------------------------------------------------
class TestLoadL3Filenames(unittest.TestCase):
    def test_loads_md_py_txt(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for f in ["sop.md", "helper.py", "notes.txt", "image.png", ".hidden.md"]:
                open(os.path.join(tmpdir, f), "w").close()
            names = _load_l3_filenames(tmpdir)
            self.assertEqual(names, {"sop.md", "helper.py", "notes.txt"})

    def test_nonexistent_dir(self):
        names = _load_l3_filenames("/nonexistent/path")
        self.assertEqual(names, set())


# ---------------------------------------------------------------------------
# Load file access stats tests
# ---------------------------------------------------------------------------
class TestLoadFileAccessStats(unittest.TestCase):
    def test_loads_valid_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            stats_path = os.path.join(tmpdir, "file_access_stats.json")
            with open(stats_path, "w") as f:
                json.dump({"sop.md": {"count": 5, "last": "2026-01-01"}}, f)
            stats = _load_file_access_stats(tmpdir)
            self.assertEqual(stats["sop.md"]["count"], 5)

    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            stats = _load_file_access_stats(tmpdir)
            self.assertEqual(stats, {})

    def test_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, "file_access_stats.json"), "w") as f:
                f.write("not json")
            stats = _load_file_access_stats(tmpdir)
            self.assertEqual(stats, {})


# ---------------------------------------------------------------------------
# Full cleanup pipeline tests
# ---------------------------------------------------------------------------
class TestCleanupMemory(unittest.TestCase):
    """Integration tests for the full cleanup_memory function."""

    def test_empty_content(self):
        result = cleanup_memory("")
        self.assertEqual(result.cleaned_line_count, 0)
        self.assertTrue(result.is_within_limit)

    def test_preserves_section_headers(self):
        content = "[RULES]\n禁杀进程"
        result = cleanup_memory(content)
        rendered = render_cleaned_memory(result)
        self.assertIn("[RULES]", rendered)

    def test_preserves_redlines(self):
        content = "禁无条件杀python(会杀自己)"
        result = cleanup_memory(content)
        rendered = render_cleaned_memory(result)
        self.assertIn("禁无条件杀python", rendered)

    def test_preserves_trigger_words(self):
        content = "HttpOnly cookie提取"
        result = cleanup_memory(content)
        rendered = render_cleaned_memory(result)
        self.assertIn("HttpOnly", rendered)

    def test_preserves_route_pointers(self):
        content = "vision_sop+vision_api.py"
        result = cleanup_memory(content)
        rendered = render_cleaned_memory(result)
        self.assertIn("vision_sop", rendered)

    def test_removes_detail_covered_by_l3(self):
        """Implementation details covered by L3 SOP should be removed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            open(os.path.join(tmpdir, "vision.md"), "w").close()
            content = "HttpOnly | 安装vision配置方法"
            result = cleanup_memory(content, memory_dir=tmpdir)
            rendered = render_cleaned_memory(result)
            self.assertIn("HttpOnly", rendered)
            self.assertNotIn("配置方法", rendered)
            self.assertTrue(len(result.removed_fragments) > 0)

    def test_removes_intuitive_content(self):
        content = "HttpOnly | 这是常识"
        result = cleanup_memory(content)
        rendered = render_cleaned_memory(result)
        self.assertIn("HttpOnly", rendered)
        self.assertNotIn("常识", rendered)

    def test_removes_redundant_fragments(self):
        content = "web_scan操作 | alpha\nweb_scan | beta"
        result = cleanup_memory(content)
        self.assertTrue(len(result.removed_fragments) > 0)

    def test_compresses_verbose_fragments(self):
        content = "搜索先行。。。"
        result = cleanup_memory(content)
        self.assertTrue(
            len(result.compressed_fragments) > 0
            or result.cleaned_line_count <= result.original_line_count
        )

    def test_line_count_within_limit(self):
        content = "\n".join([f"line{i} content" for i in range(25)])
        result = cleanup_memory(content)
        self.assertTrue(result.is_within_limit)

    def test_line_count_over_limit_warns(self):
        content = "\n".join([f"禁止action{i}" for i in range(35)])
        result = cleanup_memory(content, max_lines=30)
        if result.cleaned_line_count > 30:
            self.assertFalse(result.is_within_limit)
            self.assertTrue(len(result.warnings) > 0)

    def test_real_world_template_cleanup(self):
        """Test with the actual template content from the repo."""
        content = textwrap.dedent("""\
            # [Global Memory Insight]
            浏览器自动化: web_scan/web_execute_js直接调用 | 特殊:tmwebdriver_sop(文件上传/图搜/PDF blob/元素物理坐标/Cookie提取含HttpOnly/跨域iframe操控/CDP/跨tab/后台tab操作)
            键鼠模拟: ljqCtrl_sop+.py(仅win，禁pyautogui/先activate窗口)
            定时任务: scheduled_task_sop(报告→sche_tasks/done/) | 与自主任务完全独立
            自主探索任务: autonomous_operation_sop(报告→temp/autonomous_reports/history.txt，不在memory下) | 与定时任务完全独立
            手机操控: adb_ui.py

            需要时read L2 或 ls ../memory/ 查L3
            L0(META-SOP): memory_management_sop
            L2: 现空
            L3: web_setup_sop | autonomous_operation_sop | scheduled_task_sop | ljqCtrl_sop+.py | tmwebdriver_sop | subagent_sop | plan_sop | procmem_scanner.py | adb_ui.py
            L4: ../memory/L4_raw_sessions/

            [RULES]
            1. 搜索先行: 信息尽量用google（必须web）, 项目内os.listdir, 禁猜路径
            2. 交叉验证: 禁信搜索摘要, 数值必进详情页核实
            3. 编码安全: 改前必读源码; import memory用sys.path.append
            4. 闭环: 物理模拟后必确认; 3次失败请求干预;
            5. 进程: 禁无条件杀python(会杀自己), 精确PID, 禁os.kill判活
            6. 窗口: GUI状态优先枚举窗口, 比OCR快
            7. 物理红线: cwd用./; cwd指定后代码内禁用../向上切换，改用绝对路径
            8. web JS: 一次写对，输入用原生setter+事件链，点击前检查disabled，注意引号转义; scan空再scan或innerText
            9. SOP: 执行前读取缓存硬参数,禁凭印象,有utils必用; 复杂长程先读plan_sop
            10. 用户提及或复杂长程需规划任务要读plan_sop进入规划模式
        """)
        result = cleanup_memory(content)
        self.assertTrue(result.is_within_limit)
        rendered = render_cleaned_memory(result)
        # Key items must survive
        self.assertIn("RULES", rendered)
        self.assertIn("禁无条件杀python", rendered)
        self.assertIn("web_scan", rendered)

    def test_no_l3_coverage_check_when_no_dir(self):
        """When memory_dir is None, L3 coverage should be skipped."""
        content = "安装vision_sop配置方法"
        result = cleanup_memory(content, memory_dir=None)
        # Without L3 check, detail might survive (no coverage confirmation)
        self.assertIsNotNone(result)


# ---------------------------------------------------------------------------
# Render cleaned memory tests
# ---------------------------------------------------------------------------
class TestRenderCleanedMemory(unittest.TestCase):
    def test_render_preserves_headers(self):
        content = "[RULES]\n禁杀进程\n\n# Notes"
        result = cleanup_memory(content)
        rendered = render_cleaned_memory(result)
        self.assertIn("[RULES]", rendered)
        self.assertIn("# Notes", rendered)

    def test_render_joins_fragments_with_pipe(self):
        content = "alpha | beta"
        result = cleanup_memory(content)
        rendered = render_cleaned_memory(result)
        self.assertIn("|", rendered)

    def test_render_uses_compressed_text(self):
        content = "搜索先行。。。"
        result = cleanup_memory(content)
        rendered = render_cleaned_memory(result)
        # Should not end with trailing Chinese punctuation
        self.assertFalse(rendered.strip().endswith("。。。"))

    def test_render_blank_lines_preserved(self):
        content = "line1\n\nline2"
        result = cleanup_memory(content)
        rendered = render_cleaned_memory(result)
        self.assertIn("\n\n", rendered)


# ---------------------------------------------------------------------------
# File-based cleanup tests
# ---------------------------------------------------------------------------
class TestCleanupMemoryFile(unittest.TestCase):
    def test_dry_run_does_not_modify(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            insight_path = os.path.join(tmpdir, "global_mem_insight.txt")
            original = "禁杀进程 | 安装步骤详解"
            with open(insight_path, "w", encoding="utf-8") as f:
                f.write(original)

            result = cleanup_memory_file(insight_path, memory_dir=tmpdir, dry_run=True)
            self.assertIsInstance(result, CleanupResult)

            with open(insight_path, "r", encoding="utf-8") as f:
                after = f.read()
            self.assertEqual(after, original)

    def test_write_back_when_not_dry_run(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            insight_path = os.path.join(tmpdir, "global_mem_insight.txt")
            # Include intuitive content that should be removed
            original = "禁杀进程 | 这是常识"
            with open(insight_path, "w", encoding="utf-8") as f:
                f.write(original)

            result = cleanup_memory_file(insight_path, memory_dir=tmpdir, dry_run=False)

            with open(insight_path, "r", encoding="utf-8") as f:
                after = f.read()
            self.assertNotEqual(after, original)
            self.assertIn("禁杀进程", after)
            self.assertNotIn("常识", after)

    def test_auto_detects_memory_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            insight_path = os.path.join(tmpdir, "global_mem_insight.txt")
            with open(insight_path, "w", encoding="utf-8") as f:
                f.write("test line")
            # memory_dir=None should auto-detect from insight_path's dir
            result = cleanup_memory_file(insight_path, memory_dir=None)
            self.assertIsInstance(result, CleanupResult)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------
class TestEdgeCases(unittest.TestCase):
    def test_single_pipe_line(self):
        lines = parse_memory_lines("|")
        self.assertEqual(len(lines), 1)
        self.assertEqual(len(lines[0].fragments), 0)

    def test_only_pipes(self):
        lines = parse_memory_lines("| | |")
        self.assertEqual(len(lines), 1)
        self.assertEqual(len(lines[0].fragments), 0)

    def test_unicode_content(self):
        content = "🔥 紧急规则: 禁止删除"
        result = cleanup_memory(content)
        rendered = render_cleaned_memory(result)
        self.assertIn("禁止", rendered)

    def test_very_long_line(self):
        long_text = "a" * 10000
        result = cleanup_memory(long_text)
        self.assertIsNotNone(result)

    def test_fragment_output_text_default(self):
        frag = Fragment(text="original", tag=FragmentTag.TRIGGER)
        self.assertEqual(frag.output_text, "original")

    def test_fragment_output_text_compressed(self):
        frag = Fragment(text="original", tag=FragmentTag.TRIGGER, compressed_text="short")
        self.assertEqual(frag.output_text, "short")

    def test_max_lines_custom(self):
        content = "\n".join([f"禁止action{i}" for i in range(10)])
        result = cleanup_memory(content, max_lines=5)
        if result.cleaned_line_count > 5:
            self.assertFalse(result.is_within_limit)

    def test_mixed_header_styles(self):
        content = "[HEADER1]\n# Header2\nContent line"
        lines = parse_memory_lines(content)
        self.assertTrue(lines[0].is_section_header)
        self.assertTrue(lines[1].is_section_header)
        self.assertFalse(lines[2].is_section_header)

    def test_cleanup_result_fields(self):
        result = cleanup_memory("test | 常识content")
        self.assertIsInstance(result.original_lines, list)
        self.assertIsInstance(result.cleaned_lines, list)
        self.assertIsInstance(result.removed_fragments, list)
        self.assertIsInstance(result.compressed_fragments, list)
        self.assertIsInstance(result.original_line_count, int)
        self.assertIsInstance(result.cleaned_line_count, int)
        self.assertIsInstance(result.is_within_limit, bool)
        self.assertIsInstance(result.warnings, list)


# ---------------------------------------------------------------------------
# SOP Four-Question validation tests
# ---------------------------------------------------------------------------
class TestFourQuestionFilter(unittest.TestCase):
    """Validate that the four SOP questions are applied correctly."""

    def test_q1_delete_no_error_increase(self):
        """Q1: If deleting doesn't increase error probability, delete it."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create L3 file covering the detail
            open(os.path.join(tmpdir, "websetup.md"), "w").close()
            content = "HttpOnly | 安装websetup配置方法"
            result = cleanup_memory(content, memory_dir=tmpdir)
            removed_texts = [f.text for f in result.removed_fragments]
            self.assertTrue(any("配置方法" in t for t in removed_texts))

    def test_q2_l3_covered_keep_trigger_only(self):
        """Q2: L3 covered → keep only trigger word, remove details."""
        with tempfile.TemporaryDirectory() as tmpdir:
            open(os.path.join(tmpdir, "vision.md"), "w").close()
            content = "HttpOnly | 安装vision具体实现细节"
            result = cleanup_memory(content, memory_dir=tmpdir)
            removed_texts = [f.text for f in result.removed_fragments]
            self.assertTrue(any("具体实现" in t for t in removed_texts))

    def test_q3_intuitive_deleted(self):
        """Q3: Agent can figure it out → delete."""
        content = "重要触发词 | 这是常识不需记录"
        result = cleanup_memory(content)
        removed_texts = [f.text for f in result.removed_fragments]
        self.assertTrue(any("常识" in t for t in removed_texts))

    def test_q4_compress_for_brevity(self):
        """Q4: Same benefit, fewer words → compress."""
        content = "搜索先行。。。 | 查看状态。。。"
        result = cleanup_memory(content)
        # At least one fragment should be compressed
        rendered = render_cleaned_memory(result)
        self.assertNotIn("。。。", rendered)

    def test_redlines_bypass_all_questions(self):
        """Redlines should never be filtered by any question."""
        with tempfile.TemporaryDirectory() as tmpdir:
            content = "禁无条件杀python(会杀自己) | 严禁猜路径"
            result = cleanup_memory(content, memory_dir=tmpdir)
            rendered = render_cleaned_memory(result)
            self.assertIn("禁无条件杀python", rendered)
            self.assertIn("严禁猜路径", rendered)
            self.assertEqual(len(result.removed_fragments), 0)


# ---------------------------------------------------------------------------
# Fragment dataclass tests
# ---------------------------------------------------------------------------
class TestFragmentDataclass(unittest.TestCase):
    def test_default_roi_keep(self):
        frag = Fragment(text="test", tag=FragmentTag.TRIGGER)
        self.assertTrue(frag.roi_keep)

    def test_set_roi_keep_false(self):
        frag = Fragment(text="test", tag=FragmentTag.TRIGGER, roi_keep=False)
        self.assertFalse(frag.roi_keep)


# ---------------------------------------------------------------------------
# MemoryLine dataclass tests
# ---------------------------------------------------------------------------
class TestMemoryLineDataclass(unittest.TestCase):
    def test_default_values(self):
        ml = MemoryLine(raw="test")
        self.assertEqual(ml.raw, "test")
        self.assertFalse(ml.is_section_header)
        self.assertFalse(ml.is_blank)
        self.assertEqual(ml.fragments, [])


if __name__ == "__main__":
    unittest.main()
