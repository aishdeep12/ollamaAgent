import os
from huggingface_hub import InferenceClient

DEFAULT_IMAGE_MODEL = "black-forest-labs/FLUX.1-dev"
DEFAULT_VIDEO_MODEL = "Wan-AI/Wan2.2-TI2V-5B"

class HuggingFaceClient:

    def __init__(self):
        # "auto" picks a provider that serves the chosen model
        self.client = InferenceClient(
            provider="auto",
            api_key=os.getenv("HF_API_KEY"),
        )

    def generate_image(self, prompt: str, image_title: str, model: str = DEFAULT_IMAGE_MODEL) -> str:
        # output is a PIL.Image object
        image = self.client.text_to_image(prompt, model=model)

        path = f"output_{image_title}.png"
        image.save(path)
        return path

    def generate_video(self, prompt: str, video_title: str, model: str = DEFAULT_VIDEO_MODEL) -> str:
        # output is the raw bytes of the video file
        video = self.client.text_to_video(prompt, model=model)

        path = f"output_{video_title}.mp4"
        with open(path, "wb") as f:
            f.write(video)
        return path
