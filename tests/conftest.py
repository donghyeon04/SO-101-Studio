"""모든 시험 공통 고정구."""
from pathlib import Path

import pytest

REPO_LOCAL = (Path(__file__).resolve().parents[1] / "config" / "local.yaml").resolve()


@pytest.fixture(autouse=True)
def _keep_real_runs(monkeypatch):
    """시험이 만드는 실행 기록(RunLogger)이 진짜 runs/의 보관 정리를 부르지 않게 한다(REQ-094, 2026-11-19 runs/train 체크포인트가 지워졌다).
    prune_runs 자체 시험은 core.retention에서 바로 불러 쓰므로 영향이 없다."""
    monkeypatch.setattr("so101_studio.core.logging.prune_runs", lambda *a, **k: [])


@pytest.fixture(autouse=True, scope="session")
def _no_pc_state(tmp_path_factory):
    """시험은 이 PC의 실물 상태를 읽지 않는다(REQ-130): 레포의 config/local.yaml(포트·팔·그리퍼).
    시험이 tmp에 만든 local.yaml은 그대로 읽는다. 캘리브레이션은 레포 사본(config/calibration)을 쓴다. 팔 파일은 git에 있어 PC마다 같다.
    세션 범위라 모듈·세션 범위 고정구(GUI shared_twin 등)보다 먼저 걸린다."""
    from so101_studio.core import config

    real = config._local_default
    base = tmp_path_factory.mktemp("no-pc-state")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(config, "_local_default", lambda p: base / "local.yaml" if real(p).resolve() == REPO_LOCAL else real(p))
        yield
