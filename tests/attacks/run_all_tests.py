"""Run all 15 per-class attack & benign pattern test suites (75 total patterns)."""
import sys
import importlib.util
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
TEST_FILES = ['test_benign.py', 'test_bot.py', 'test_ddos.py', 'test_dos_goldeneye.py', 'test_dos_hulk.py', 'test_dos_slowhttptest.py', 'test_dos_slowloris.py', 'test_ftp_patator.py', 'test_heartbleed.py', 'test_infiltration.py', 'test_portscan.py', 'test_ssh_patator.py', 'test_web_brute_force.py', 'test_web_sql_injection.py', 'test_web_xss.py']

if __name__ == "__main__":
    passed_classes = 0
    for tf in TEST_FILES:
        spec = importlib.util.spec_from_file_location(tf[:-3], TESTS_DIR / tf)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ok = mod.run_class_tests(mod.TARGET_CLASS, mod.CLASS_OVERVIEW, mod.PATTERNS)
        if ok:
            passed_classes += 1

    print("\n" + "#" * 88)
    print(f"FINAL SCOREBOARD: {passed_classes}/{len(TEST_FILES)} classes passed all 5 patterns!")
    print("#" * 88)
    sys.exit(0 if passed_classes == len(TEST_FILES) else 1)
