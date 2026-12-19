"""Regression checks for optional SMPL parser imports."""

import importlib.util
import subprocess
import sys
import textwrap

import pytest


def test_parser_reports_missing_torch():
    """The direct parser import reports the original missing dependency."""
    code = textwrap.dedent("""
        import importlib
        import importlib.abc
        import sys

        class WithoutTorch(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "torch":
                    raise ModuleNotFoundError("No module named 'torch'", name="torch")

        sys.meta_path.insert(0, WithoutTorch())
        from loco_mujoco import smpl

        assert smpl.SMPLH_BONE_ORDER_NAMES
        try:
            importlib.import_module("loco_mujoco.smpl.parser")
        except ModuleNotFoundError as exc:
            assert exc.name == "torch"
        else:
            raise AssertionError("The parser imported without Torch")
    """)
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("torch", "smplx", "joblib", "tqdm")),
    reason="requires the optional smpl dependencies",
)
def test_retargeting_reports_missing_parser_symbol():
    """The retargeting check names a symbol missing from an incomplete smplx API."""
    code = textwrap.dedent("""
        import smplx.lbs

        del smplx.lbs.batch_rigid_transform
        from loco_mujoco.smpl import retargeting

        try:
            retargeting.check_optional_imports()
        except ImportError as exc:
            assert "batch_rigid_transform" in str(exc)
            assert isinstance(exc.__cause__, ImportError)
        else:
            raise AssertionError("check_optional_imports() did not raise")
    """)
    subprocess.run([sys.executable, "-c", code], check=True)
