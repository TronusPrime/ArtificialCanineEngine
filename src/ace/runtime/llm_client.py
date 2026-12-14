import json, socket, urllib.request, urllib.error

class LlamaCppClient:
    def __init__(self, base_url="http://127.0.0.1:8090", temperature=0.7, max_tokens=120):
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
    
    def complete(self, system, user, grammar, seed, timeout_s) -> str:
        body = {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "grammar": grammar,
            "seed": seed,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": {"enable_thinking": False}
        }
        
        try:
            req = urllib.request.Request(self.base_url + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            resp = urllib.request.urlopen(req, timeout=timeout_s)
            reply = json.loads(resp.read())
            return reply["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            raise ConnectionError("[complete]: ConnectionError as HTTPError- llama.cpp timed out") from e
        except urllib.error.URLError as e:
            if isinstance(e.reason, (socket.timeout, TimeoutError)):
                raise TimeoutError("[complete]: Timeout Error- llama.cpp timed out") from e
            else:
                raise ConnectionError("[complete]: Connection Error- llama.cpp timed out") from e
        except (socket.timeout, TimeoutError) as e:
            raise TimeoutError("[complete]: Timeout Error- llama.cpp timed out") from e
        except (KeyError, IndexError, TypeError) as e:
            raise ValueError("[complete]: Value Error- llama.cpp timed out") from e
