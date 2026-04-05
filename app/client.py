import asyncio
import queue

from loguru import logger

from app.agent.pipeline import AgentPipeline
from app.agent.tools.shutdown import ShutdownTool
from app.core import log
from app.io.player import SpeakerPlayer
from app.io.recorder import MicrophoneRecorder

log.setup()


shutdown_event = asyncio.Event()


async def run():
    recorder_q = asyncio.Queue(maxsize=500)
    player_q = queue.Queue(maxsize=350)

    mic = MicrophoneRecorder(recorder_q)
    speaker = SpeakerPlayer(player_q)
    pipeline = AgentPipeline(recorder_q, player_q)

    # The event is owned here — ShutdownTool sets it, we watch it.
    shutdown_event = asyncio.Event()
    pipeline.agent.tools.register(ShutdownTool(shutdown_event))

    mic.start()
    speaker.start()

    try:
        pipeline_task = asyncio.create_task(pipeline.start())
        shutdown_task = asyncio.create_task(shutdown_event.wait())

        done, _ = await asyncio.wait(
            [pipeline_task, shutdown_task],
            return_when=asyncio.FIRST_COMPLETED,
        )

        if shutdown_task in done:
            logger.info("[Client]: Shutdown requested by agent.")

    except KeyboardInterrupt:
        logger.info("[Client]: KeyboardInterrupt — shutting down.")

    finally:
        await pipeline.stop()
        mic.stop()
        speaker.stop()


if __name__ == "__main__":
    asyncio.run(run())
