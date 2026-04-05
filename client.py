import asyncio
import queue

from loguru import logger

from app.core import log
from app.io.player import SpeakerPlayer
from app.io.recorder import MicrophoneRecorder
from app.pipeline import AgentPipeline

log.setup()


async def run():

    recorder_q = asyncio.Queue(maxsize=500)
    player_q = queue.Queue(maxsize=350)

    mic = MicrophoneRecorder(recorder_q)
    speaker = SpeakerPlayer(player_q)
    pipeline = AgentPipeline(recorder_q, player_q)

    mic.start()
    speaker.start()

    try:
        await pipeline.start()

    except KeyboardInterrupt:
        logger.info("Shutting down...")

    finally:
        await pipeline.stop()
        mic.stop()
        speaker.stop()


if __name__ == "__main__":
    asyncio.run(run())
