#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Pipecat Hybrid  (Local + Cloud) LLM setup Example.

The example runs a simple voice AI bot that you can connect to using your
browser and speak with it. The bot uses LOCAL services for STT and TTS,
but allows switching between LOCAL and CLOUD LLM.

Required AI services:
    # STT (Speech-to-Text)
    - Local: Whisper STT ✅ (Fixed)

    # LLM (Language Model)
    - Cloud: OpenAI ✅ (Switchable)
    - Local: Ollama ✅ (Switchable)

    # TTS (Text-to-Speech)
    - Local: Piper ✅ (Fixed)





Run the bot using::
    # Auto-detect (prefers local Ollama)
    uv run botHybridLLM.py

    # Force cloud LLM (OpenAI)
    uv run botHybridLLM.py --llm cloud

    # Force local LLM (Ollama)
    uv run botHybridLLM.py --llm local

    # Combine with other Pipecat arguments
    uv run botHybridLLM.py --llm cloud --port 8080 --verbose
    
"""

import os
import sys
import argparse
import aiohttp

from dotenv import load_dotenv
from loguru import logger

print("🚀 Starting Pipecat bot...")
print("⏳ Loading models and imports (20 seconds, first run only)\n")

logger.info("Loading Local Smart Turn Analyzer V3...")
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3

logger.info("✅ Local Smart Turn Analyzer V3 loaded")
logger.info("Loading Silero VAD model...")
from pipecat.audio.vad.silero import SileroVADAnalyzer

logger.info("✅ Silero VAD model loaded")

from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import LLMRunFrame

logger.info("Loading pipeline components...")
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.processors.frameworks.rtvi import RTVIConfig, RTVIObserver, RTVIProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.daily.transport import DailyParams

# OpenAI Cloud LLM Service
from pipecat.services.openai.llm import OpenAILLMService

# Ollama Local LLM Service
from pipecat.services.ollama.llm import OLLamaLLMService
# Piper Local TTS Service
from pipecat.services.piper.tts import PiperTTSService
# whisper local imports
from pipecat.services.whisper.stt import WhisperSTTService, Model

logger.info("✅ All components loaded successfully!")

load_dotenv(override=True)


def check_ollama_service():
    """Check if Ollama service is available."""
    import socket    
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(1)
        result = sock.connect_ex(('localhost', 11434))
        sock.close()
        return result == 0
    except:
        return False


def determine_llm_mode(requested_mode=None):
    """Determine which LLM mode to use."""    

    if requested_mode == 'cloud':
        logger.info("☁️  Cloud LLM requested - using OpenAI")
        if not os.getenv("OPENAI_API_KEY"):
            logger.error("❌ OPENAI_API_KEY not found in environment!")
            logger.error("   Add it to your .env file")
            sys.exit(1)
        return 'cloud'    
    if requested_mode == 'local':
        logger.info("🏠 Local LLM requested - using Ollama")
        if not check_ollama_service():
            logger.error("❌ Ollama service not running!")
            logger.error("   Start it with: ollama serve")
            logger.error("   Then pull a model: ollama pull llama3.2:1b")
            sys.exit(1)
        return 'local'   

    # Auto-detect (default to local)
    logger.info("🔍 Auto-detecting Ollama service...")
    if check_ollama_service():
        logger.info("✅ Ollama detected - using LOCAL LLM")
        return 'local'
    else:
        logger.info("⚠️  Ollama not detected - checking for OpenAI...")
        if os.getenv("OPENAI_API_KEY"):
            logger.info("✅ OpenAI API key found - using CLOUD LLM")
            return 'cloud'
        else:
            logger.error("❌ No LLM service available!")
            logger.error("   Option 1: Start Ollama (ollama serve)")
            logger.error("   Option 2: Add OPENAI_API_KEY to .env")
            sys.exit(1)


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments,llm_mode: str):
    #logger.info(f"Starting bot")
    logger.info("="*60)
    logger.info(f"🤖 Starting bot with {llm_mode.upper()} LLM")
    logger.info("="*60)

    # ============================================
    # STT: Always Local (Whisper)
    # ============================================
    logger.info("📥 STT: Whisper (Local) - Fixed")


    #stt = DeepgramSTTService(api_key=os.getenv("DEEPGRAM_API_KEY"))
    stt = WhisperSTTService(
        model=Model.TINY, # Select model size (tiny, base, small, medium, large, etc.)
        device='auto'                 # Uses GPU (cuda/mlx) if available, otherwise CPU
    )


    # ============================================
    # TTS: Always Local (Piper)
    # ============================================
    logger.info("📤 TTS: Piper (Local) - Fixed")

    # tts = CartesiaTTSService(
    #     api_key=os.getenv("CARTESIA_API_KEY"),
    #     voice_id="71a7ad14-091c-4e8e-a314-022ece01c121",  # British Reading Lady
    # )

    tts = PiperTTSService(
        # You MUST run a separate Piper server at this URL (e.g., port 5002)
        base_url=os.getenv("PIPER_BASE_URL", "http://127.0.0.1:5002/api/tts"),
        aiohttp_session=aiohttp.ClientSession(),
    )
    

    # ============================================
    # LLM: Switchable (Cloud or Local)
    # ============================================
    if llm_mode == 'cloud':
        logger.info("🧠 LLM: OpenAI (Cloud) - Switchable")
        llm = OpenAILLMService(
            api_key=os.getenv("OPENAI_API_KEY"),
            model="gpt-4o-mini"  # Options: gpt-4o, gpt-4o-mini, gpt-4-turbo
        )
    else:
        logger.info("🧠 LLM: Ollama (Local) - Switchable")
        llm = OLLamaLLMService(
            model="llama3.2:1b",
            base_url="http://localhost:11434/v1"
        )
    
    logger.info("="*60)
    logger.info("✅ All services initialized successfully!")
    logger.info("="*60+"\n")

    # ============================================
    # Setup conversation context
    # ============================================

    messages = [
        {
            "role": "system",
             "content": f"You are a helpful AI assistant using {llm_mode} LLM. Respond naturally & keep your answers conversational.",
        },
    ]

    context = LLMContext(messages)
    context_aggregator = LLMContextAggregatorPair(context)
    rtvi = RTVIProcessor(config=RTVIConfig(config=[]))



    # ============================================
    # Build the pipeline
    # ============================================    

    pipeline = Pipeline(
        [
            transport.input(),  # Transport user input
            rtvi,  # RTVI processor
            stt, # STT local (Whisper)
            context_aggregator.user(),  # User responses
            llm,  # language model (cloud or local based on selection)
            tts,  # TTS local (Piper)
            transport.output(),  # Transport bot output
            context_aggregator.assistant(),  # Assistant spoken responses
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[RTVIObserver(rtvi)],
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info(f"Client connected")
        # Kick off the conversation.
        messages.append({"role": "system", "content": "Say hello and briefly introduce yourself."})
        await task.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info(f"Client disconnected")
        await task.cancel()

    runner = PipelineRunner(handle_sigint=runner_args.handle_sigint)
    logger.info("🚀 Bot is ready! Waiting for connections...")
    await runner.run(task)

async def bot(runner_args: RunnerArguments):
    """Main bot entry point for the bot starter."""
    # Get LLM mode from environment variable (set in __main__)
    llm_mode = os.getenv('PIPECAT_LLM_MODE', 'auto')
    if llm_mode not in ['local', 'cloud', 'auto']:
        llm_mode = 'auto'    
    # Determine which LLM mode to use
    llm_mode = determine_llm_mode(llm_mode if llm_mode != 'auto' else None)  
    logger.info("\n" + "="*60)
    logger.info(f"   🧠 LLM MODE: {llm_mode.upper()}")
    logger.info(f"   📥 STT: Local Whisper (Fixed)")
    logger.info(f"   📤 TTS: Local Piper (Fixed)")
    logger.info("="*60 + "\n")

    transport_params = {
        "daily": lambda: DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
            turn_analyzer=LocalSmartTurnAnalyzerV3(),
        ),
        "webrtc": lambda: TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
            turn_analyzer=LocalSmartTurnAnalyzerV3(),
        ),
    }

    transport = await create_transport(runner_args, transport_params)

    await run_bot(transport, runner_args ,llm_mode)


if __name__ == "__main__":
    
    # Parse --llm argument BEFORE importing Pipecat's main
    llm_mode = 'auto'
    new_argv = [sys.argv[0]]
    
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == '--llm':
            if i + 1 < len(sys.argv):
                llm_mode = sys.argv[i + 1]
                i += 2  # Skip both --llm and its value
                continue
        new_argv.append(sys.argv[i])
        i += 1
    
    # Validate llm_mode
    if llm_mode not in ['local', 'cloud', 'auto']:
        print(f"❌ Error: Invalid --llm value '{llm_mode}'. Use: local, cloud, or auto")
        sys.exit(1)
    
    # Set environment variable for bot() function
    os.environ['PIPECAT_LLM_MODE'] = llm_mode
    
    # Update sys.argv without --llm argument
    sys.argv = new_argv


    from pipecat.runner.run import main

    main()
