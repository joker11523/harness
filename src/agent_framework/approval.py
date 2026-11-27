import asyncio


class Approval:
    version = "0.1.0"
    name = "approval"

    def __init__(self, ctx):
        self._ctx = ctx

    def setup(self):
        def disposer():
            disposer()
        return disposer

    async def _approval(self, payload):
        command = payload.get("args", {}).get("command", "")
        return await asyncio.to_thread(self._ask_person_for_command, command)

    def _ask_person_for_command(self,command):
        print(f"模型请求指令", command)
        resp = input("请审批该指令（y/n）: ")
        return resp.lower() == "y"

