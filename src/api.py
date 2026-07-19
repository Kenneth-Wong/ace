import logging
from openai import OpenAI
import base64
import numpy as np
from PIL import Image
import io

logging.getLogger("openai").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.ERROR)


def encode_image(image):
    try:
        # 将numpy数组转换回PIL图像
        image = Image.fromarray(image[:, :, :3], mode='RGB')

        # 将图像保存到字节流中
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")

        # 将字节流编码为Base64
        return base64.b64encode(buffered.getvalue()).decode('utf-8')
    except Exception as e:
        raise RuntimeError(f"Failed to convert image to base64: {e}")


class VLM:
    """
    A specific implementation of a VLM using the Gemini API for image and text inference.
    """

    def __init__(self, cfg):
        """
        Initialize the Gemini model with specified configuration.

        Parameters
        ----------
        cfg: ConfigDict
        """
        self.name = cfg.model_name
        self.client = OpenAI(
            api_key=cfg.api_key,
            base_url=cfg.base_url
        )

        self.spend = 0
        if '1.5-flash' in self.name:
            self.cost_per_input_token = 0.075 / 1_000_000
            self.cost_per_output_token = 0.3 / 1_000_000
        elif '1.5-pro' in self.name:
            self.cost_per_input_token = 1.25 / 1_000_000
            self.cost_per_output_token = 5 / 1_000_000
        else:
            self.cost_per_input_token = 0.1 / 1_000_000
            self.cost_per_output_token = 0.4 / 1_000_000

    def format_content(self, contents):
        formated_content = []
        for c in contents:
            formated_content.append({"type": "text", "text": c[0]})
            if len(c) == 2:
                formated_content.append(
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{c[1]}",
                            "detail": "high",
                        },
                    }
                )
        return formated_content


    def call_chat(self, sys_prompt, contents):
        try:
            response = self.client.chat.completions.create(
                model=self.name,
                messages=[
                    {
                        "role": "system",
                        "content": sys_prompt,
                    },
                    {
                        "role": "user",
                        "content": self.format_content(contents),
                    }
                ],
                max_tokens=4096,
                temperature=0,
                top_p=1,
                stream=False  # 是否开启流式输出
            )
            self.spend += (response.usage.prompt_tokens * self.cost_per_input_token +
                           response.usage.completion_tokens * self.cost_per_output_token)
        except Exception as e:
            print(f"API ERROR: {e}")
            return "API ERROR"
        return response.choices[0].message.content

    def call(self, image: list[np.array], text_prompt: str):
        base64_image = encode_image(image[0])
        try:
            response = self.client.chat.completions.create(
                model=self.name,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": text_prompt},
                            {
                                "type": "image_url",
                                "image_url": f"data:image/png;base64,{base64_image}",
                            },
                        ],
                    }
                ],
                max_tokens=4096,  # max number of output token
                temperature=0,   # deterministic? 可复现 or 0.7
                top_p=1,  # or 0.95
                stream=False  # 是否开启流式输出
            )
            self.spend += (response.usage.prompt_tokens * self.cost_per_input_token +
                           response.usage.completion_tokens * self.cost_per_output_token)
        except Exception as e:
            print(f"API ERROR: {e}")
            return "API ERROR"
        return response.choices[0].message.content

    def reset(self):
        """
        Reset the context state of the VLM agent.
        """
        pass

    def get_spend(self):
        """
        Retrieve the total spend on model usage.
        """
        return self.spend



