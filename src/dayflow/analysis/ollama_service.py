"""Ollama HTTP service implementation for local models."""

import logging
import os
import json
from typing import List, Optional
from pathlib import Path
from datetime import datetime

import requests

from dayflow.analysis.llm_service import LLMService, ActivitySegment
from dayflow.core.video_processor import VideoProcessor

logger = logging.getLogger(__name__)


class OllamaService(LLMService):
    """
    Ollama HTTP-backed service.

    Vision support uses base64-encoded images in JSON POST payload per Ollama API:
    POST /api/generate {"model": "llava", "prompt": "...", "images": ["b64", ...], "stream": false}
    Multipart form upload is NOT supported by Ollama's /api/generate; previous attempt removed.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "llama3.2",
        base_url: Optional[str] = None,
    ):
        super().__init__(api_key=api_key)
        # Allow overriding via env var OLLAMA_URL or explicit base_url
        self.base_url = base_url or os.environ.get("OLLAMA_URL") or "http://localhost:11434"
        self.model_name = model_name
        logger.info(f"OllamaService configured for model={model_name} base_url={self.base_url}")

    def _call_generate(self, prompt: str, images_b64: Optional[List[str]] = None, timeout: int = 60) -> Optional[str]:
        """Call Ollama /api/generate with optional base64 images list (stream disabled)."""
        try:
            url = f"{self.base_url.rstrip('/')}/api/generate"
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
                # "temperature": 0.2,
            }
            if images_b64:
                payload["images"] = images_b64
            resp = requests.post(url, json=payload, timeout=timeout)
            resp.raise_for_status()
            data = resp.json() if resp.headers.get("Content-Type","" ).startswith("application/json") else {}
            if isinstance(data, dict):
                # Standard Ollama field
                if "response" in data and isinstance(data["response"], str):
                    return data["response"].strip()
                # Fallback fields from earlier implementation attempts
                for key in ("text", "output"):
                    if key in data and isinstance(data[key], str):
                        return data[key].strip()
            # Fallback to raw text
            return resp.text.strip()
        except Exception as e:
            logger.error(f"Ollama generate request failed: {e}")
            return None

    # Removed _call_generate_multipart (Ollama expects base64 images in JSON, not multipart)

    def analyze_video(self, video_path: Path, context: Optional[str] = None) -> List[ActivitySegment]:
        # Use frame-based analysis for local Ollama models
        try:
            processor = VideoProcessor()
            # Extract a small number of representative frames
            frames = processor.extract_frames(video_path, num_frames=3)

            # Build timestamps evenly spaced using video duration
            info = processor.get_video_info(video_path)
            duration = info.get("duration", 0)
            timestamps = []
            if frames and duration and len(frames) > 0:
                for i in range(len(frames)):
                    ts = datetime.now()
                    try:
                        # Evenly space timestamps across duration
                        seconds = (i * duration) / max(1, len(frames) - 1)
                        ts = datetime.fromtimestamp(datetime.now().timestamp() - duration + seconds)
                    except Exception:
                        pass
                    timestamps.append(ts)
            else:
                # Fallback: use now for all timestamps
                timestamps = [datetime.now() for _ in frames]

            activities = self.analyze_frames(frames, timestamps, context=context)

            # Cleanup extracted frames
            try:
                for p in frames:
                    try:
                        Path(p).unlink()
                    except Exception:
                        pass
            except Exception:
                pass

            return activities

        except Exception as e:
            logger.error(f"Error in analyze_video (Ollama): {e}", exc_info=True)
            return []

    def analyze_frames(self, frame_paths: List[Path], timestamps: List[datetime], context: Optional[str] = None) -> List[ActivitySegment]:
        if not frame_paths or not timestamps:
            logger.error("No frames or timestamps provided to OllamaService.analyze_frames")
            return []

        try:
            # Build prompt
            prompt = self.get_analysis_prompt(is_video=False)
            if context:
                prompt = f"Previous context: {context}\n\n" + prompt

            # Append frame timestamp information to help model map indices
            time_info = "\n\nFrame timestamps:\n"
            for i, ts in enumerate(timestamps[: len(frame_paths)]):
                try:
                    time_info += f"Frame {i}: {ts.strftime('%H:%M:%S')}\n"
                except Exception:
                    time_info += f"Frame {i}: unknown\n"

            prompt = prompt + time_info

            # Convert frames to base64 strings (JPEG) for Ollama vision models
            images_b64: List[str] = []
            for p in frame_paths:
                try:
                    with open(p, "rb") as f:
                        import base64
                        images_b64.append(base64.b64encode(f.read()).decode('utf-8'))
                except Exception as e:
                    logger.warning(f"Failed to read frame {p}: {e}")

            logger.info(f"Sending frame analysis request to Ollama (model={self.model_name}) with {len(images_b64)} images")
            text = self._call_generate(prompt, images_b64=images_b64, timeout=1200)
            if not text:
                logger.error("No response text from Ollama")
                return []

            # Extract JSON array from response
            json_start = text.find("[")
            json_end = text.rfind("]") + 1
            if json_start == -1 or json_end == 0:
                logger.error("No JSON array found in Ollama response")
                return []

            json_str = text[json_start:json_end]
            try:
                activities_data = json.loads(json_str)
            except Exception as e:
                logger.error(f"Failed to parse JSON from Ollama response: {e}")
                logger.debug(f"Response text: {text}")
                return []

            activities: List[ActivitySegment] = []
            for activity_data in activities_data:
                try:
                    start_idx = int(activity_data.get("start_index", 0))
                    end_idx = int(activity_data.get("end_index", min(len(timestamps) - 1, start_idx)))

                    start_idx = max(0, min(start_idx, len(timestamps) - 1))
                    end_idx = max(start_idx, min(end_idx, len(timestamps) - 1))

                    start_time = timestamps[start_idx]
                    end_time = timestamps[end_idx]

                    activity = ActivitySegment(
                        start_time=start_time,
                        end_time=end_time,
                        title=activity_data.get("title", "Untitled Activity"),
                        summary=activity_data.get("summary", ""),
                        category=self.parse_category(activity_data.get("category", "Other")),
                    )
                    activities.append(activity)
                except Exception as e:
                    logger.warning(f"Failed to parse Ollama activity entry: {e}")

            logger.info(f"Ollama returned {len(activities)} activities from frames")
            return activities

        except Exception as e:
            logger.error(f"Error analyzing frames with Ollama: {e}", exc_info=True)
            return []

    def test_connection(self) -> bool:
        try:
            # Small test generation to verify endpoint reachable
            resp = self._call_generate("Hello", images_b64=None, timeout=15)
            return bool(resp)
        except Exception as e:
            logger.error(f"Ollama connection test failed: {e}")
            return False

    def generate_text(self, prompt: str, timeout: int = 30) -> str:
        """Simple text generation (no images) via Ollama HTTP API."""
        resp = self._call_generate(prompt, images_b64=None, timeout=timeout)
        if resp is None:
            raise RuntimeError("Ollama generate failed")
        return resp
