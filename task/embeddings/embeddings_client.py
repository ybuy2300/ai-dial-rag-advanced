import json

import requests

OPENAI_EMBEDDINGS = 'https://api.openai.com/v1/embeddings'


class EmbeddingsClient:
    _endpoint: str
    _api_key: str
    _model: str

    def __init__(self, deployment_name: str, api_key: str):
        if not api_key or api_key.strip() == "":
            raise ValueError("API key cannot be null or empty")

        self._endpoint = OPENAI_EMBEDDINGS
        self._api_key = api_key
        self._model = deployment_name

    def get_embeddings(
            self, inputs: str | list[str],
            dimensions: int,
            print_request: bool = True,
            print_response: bool = False
    ) -> dict[int, list[float]]:
        """
        Generate dict of indexed embeddings:
            inputs[0](text) -> [0][embedding]
            inputs[1](text) -> [1][embedding]
            ...

        Args:
            inputs: input text, can be singular string or list of strings
            dimensions: number of dimensions
            print_request: to print request in chat or not
            print_response: to print response in chat or not
        """
        if print_request:
            print(f"Searching similarities for `{inputs}` \nAnd such dimensions: {dimensions}\n📋Results:\n")

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json"
        }

        request_data = {
            "input": inputs,
            "dimensions": dimensions,
            "encoding_format": "float",
            "model": self._model
        }

        response = requests.post(
            url=self._endpoint, # Take a look at the endpoint
            headers=headers,
            json=request_data,
            timeout=60
        )

        if response.status_code == 200:
            response_json = response.json()
            data = response_json.get("data")
            if print_response:
                print("\n" + "=" * 50 + " RESPONSE " + "=" * 50)
                print(json.dumps(response_json, indent=2))
                print("=" * 108)
            return self._from_data(data)
        raise Exception(f"HTTP {response.status_code}: {response.text}")

    def _from_data(self, data: list[dict]) -> dict[int, list[float]]:
        return {embedding_obj['index']: embedding_obj['embedding'] for embedding_obj in data}
