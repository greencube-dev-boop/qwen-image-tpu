import pytest


def test_session_pool_tracks_multiple_accounts_and_matches_models():
    from session_queue import SessionPool

    pool = SessionPool()
    pool.start_loading("acct1@gmail.com", "tpu_a1", "comfy-qwen-2.1-base", "qwen_image")
    pool.start_loading("acct2@gmail.com", "tpu_a2", "baidu-unlimited-svg", "svg_maker")
    pool.mark_ready("acct1@gmail.com")
    pool.mark_ready("acct2@gmail.com")

    # Auto match finds acct1 for qwen base, acct2 for svg, None for turbo
    assert pool.find_ready_session("comfy-qwen-2.1-base").account == "acct1@gmail.com"
    assert pool.find_ready_session("baidu-unlimited-svg").account == "acct2@gmail.com"
    assert pool.find_ready_session("comfy-qwen-2.1-turbo") is None

    # Preferred account must match model and be ready
    assert pool.find_ready_session("comfy-qwen-2.1-base", preferred_account="acct2@gmail.com") is None
    assert pool.find_ready_session("comfy-qwen-2.1-base", preferred_account="acct1@gmail.com").session_name == "tpu_a1"


def test_job_queue_shares_create_edit_and_dispatches_to_matching_session(tmp_path):
    from session_queue import JobQueue, SessionPool

    state_file = tmp_path / "queue_state.json"
    pool = SessionPool()
    pool.start_loading("a1@gmail.com", "s1", "comfy-qwen-2.1-base", "qwen_image")
    pool.mark_ready("a1@gmail.com")
    pool.start_loading("a2@gmail.com", "s2", "kandinsky-imagesr-2.0", "enhancer")
    pool.mark_ready("a2@gmail.com")

    q = JobQueue(state_path=state_file)
    j1 = q.enqueue(tab="image_create", model_id="comfy-qwen-2.1-base", params={"prompt": "fox"})
    j2 = q.enqueue(
        tab="image_edit",
        model_id="comfy-qwen-2.1-base",
        params={"prompt": "make blue"},
        input_files=["fox.png"],
    )
    j3 = q.enqueue(tab="enhancer", model_id="kandinsky-imagesr-2.0", params={"upscale_factor": 2}, input_files=["a.png"])

    # Create and Edit share the qwen_image pool
    assert len(q.list_jobs(pool="qwen_image")) == 2
    assert len(q.list_jobs(pool="enhancer")) == 1

    # Claim matches j1 -> a1 and j3 -> a2 concurrently!
    claimed = q.claim_next_job(pool)
    assert claimed is not None
    job, sess = claimed
    assert job.id == j1.id
    assert sess.account == "a1@gmail.com"
    assert pool.get("a1@gmail.com").state == "busy"

    # a1 is busy so j2 waits, while a2 can still take j3
    claimed2 = q.claim_next_job(pool)
    assert claimed2 is not None
    assert claimed2[0].id == j3.id
    assert claimed2[1].account == "a2@gmail.com"

    # Completing j1 frees a1 so j2 can be claimed
    q.complete_job(j1.id, output_paths=["out/fox_0.png"], pool=pool)
    assert pool.get("a1@gmail.com").state == "ready"
    assert q.get(j1.id).output_paths == ["out/fox_0.png"]

    claimed3 = q.claim_next_job(pool)
    assert claimed3 is not None
    assert claimed3[0].id == j2.id


def test_job_queue_persists_and_recovers_interrupted_jobs(tmp_path):
    from session_queue import JobQueue, SessionPool

    state_file = tmp_path / "queue_state.json"
    pool = SessionPool()
    pool.start_loading("a1@gmail.com", "s1", "baidu-unlimited-svg", "svg_maker")
    pool.mark_ready("a1@gmail.com")

    q1 = JobQueue(state_path=state_file)
    j = q1.enqueue(tab="svg_maker", model_id="baidu-unlimited-svg", params={"temperature": 0.0}, input_files=["in.png"])
    q1.claim_next_job(pool)
    assert q1.get(j.id).status == "running"

    # Reload after simulated crash -> running job resets to queued
    q2 = JobQueue(state_path=state_file)
    q2.recover_interrupted()
    reloaded = q2.get(j.id)
    assert reloaded.status == "queued"
    assert reloaded.assigned_account is None


def test_session_pool_updates_granular_stages_and_tracks_current_job_label(tmp_path):
    from session_queue import JobQueue, SessionPool

    pool = SessionPool()
    s = pool.start_loading("a1@gmail.com", "s1", "qwen-2.1-uncensored-q4", "qwen_image")
    for stage, detail in (
        ("installing_deps", "Installing diffusers + gguf"),
        ("downloading_model", "Downloading Q4_K_M GGUF"),
        ("converting_model", "Converting GGUF -> BF16 Safetensors"),
        ("loading_model", "Pinning blocks to TPU HBM"),
        ("testing_model", "Running TPU warmup check"),
    ):
        pool.update_stage("a1@gmail.com", stage, detail=detail)
        cur = pool.get("a1@gmail.com")
        assert cur.state == stage
        assert cur.detail == detail

    pool.mark_ready("a1@gmail.com")
    q = JobQueue(state_path=tmp_path / "q.json")
    j = q.enqueue(tab="image_create", model_id="qwen-2.1-uncensored-q4", params={"prompt": "cyberpunk cat"})
    q.claim_next_job(pool)
    busy = pool.get("a1@gmail.com")
    assert busy.state == "busy"
    assert "cyberpunk cat" in busy.current_job_label


def test_job_queue_normalizes_legacy_svg_maker_pool_on_load(tmp_path):
    import json
    from session_queue import JobQueue

    state_file = tmp_path / "legacy_jobs.json"
    state_file.write_text(
        json.dumps(
            {
                "jobs": [
                    {
                        "id": "job-1",
                        "tab": "svg_maker",
                        "model_id": "baidu-unlimited-svg",
                        "params": {},
                        "input_files": ["in.png"],
                        "status": "queued",
                        "pool": "svg_maker",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    q = JobQueue(state_path=state_file)
    assert len(q.list_jobs(pool="svg")) == 1
