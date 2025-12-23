import requests

DIAL_EMBEDDINGS = 'https://ai-proxy.lab.epam.com/openai/deployments/{model}/embeddings'


class DialEmbeddingsClient:
    def __init__(self, deployment_name, api_key):
        self._deployment_name = deployment_name
        self._api_key = api_key

    def get_embeddings(self, input_list, dimensions: int):
        result = requests.post(
            DIAL_EMBEDDINGS.format(model=self._deployment_name),
            json={"input": input_list, "dimensions": dimensions},
            headers={"Api-Key": self._api_key, "Content-Type": "application/json"}
        )
        if result.status_code != 200:
            print(f"Something went wrong: {result.status_code}, {result.text}")
            return {}
        return {entry["index"]: entry["embedding"] for entry in result.json()["data"]}
