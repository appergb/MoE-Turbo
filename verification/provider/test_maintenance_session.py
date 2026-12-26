"""The local mailbox cannot reopen admission to an engine that failed to reload."""

import asyncio

import pytest

from verification.provider import test_openai_compat as openai
from windows.maintenance.operator import Operator, command, status


@pytest.mark.parametrize("following", ["status", "resume", "drain", "initial-drain"])
def test_failed_reload_stays_unavailable_until_successful_restart(service, tmp_path, following):
    engine, local, urls, key, _ = service
    calls = []

    def restart():
        calls.append("restart")
        if len(calls) == 1:
            raise RuntimeError("synthetic startup denied")

    operator = Operator(tmp_path, local, restart, dict)
    operator.ready(urls)

    async def exercise():
        stop = asyncio.Event()
        task = asyncio.create_task(operator.watch(stop))
        try:
            if following == "initial-drain":
                await asyncio.to_thread(command, tmp_path, "drain")
            with pytest.raises(RuntimeError, match="Maintenance failed"):
                await asyncio.to_thread(command, tmp_path, "reload")
            if following == "status":
                assert status(tmp_path)["phase"] == "failed"
            else:
                if following == "drain":
                    await asyncio.to_thread(command, tmp_path, "drain")
                with pytest.raises(RuntimeError, match="reload|Reload"):
                    await asyncio.to_thread(command, tmp_path, "resume")
            assert operator.phase == "failed"
            assert local.measurements.snapshot()["status"] == "draining"
            with openai.make_client(urls["openai"], key) as api:
                with pytest.raises(openai.openai.RateLimitError):
                    api.responses.create(
                        model=local.id, input="during failed restart", reasoning={"effort": "none"}
                    )
                assert not engine.history
                result = await asyncio.to_thread(command, tmp_path, "reload")
                if following in ("drain", "initial-drain"):
                    assert result["phase"] == "draining"
                    result = await asyncio.to_thread(command, tmp_path, "resume")
                assert result["phase"] == "ready"
                engine.output = "restored"
                response = api.responses.create(
                    model=local.id, input="retry", reasoning={"effort": "none"}
                )
                assert response.output_text == "restored"
            assert calls == ["restart", "restart"]
        finally:
            stop.set()
            await task
            operator.stopped()
            local.resume()

    asyncio.run(exercise())
