from typing import Callable, Any
from agent_framework.log import logger

class Context:
    def __init__(self):
        self._listeners:dict[str, list[Callable]] = {}
        self._effect:list[Callable]=[]
        self._service:dict[str,Any] = {}
        self._disposed = False

    def on(self,event:str,handler:Callable):
        if self._disposed:
            raise Exception("Context is disposed")

        self._listeners.setdefault(event,[]).append(handler)

        remove = False
        def disposer():
            nonlocal remove
            if remove:
                return
            remove = True
            try:
                self._listeners[event].remove(handler)
            except ValueError:
                pass
            if not self._listeners.get(event):
                self._listeners.pop(event,None)
        return disposer

    async def emit(self,event,payload):
        handles = self._listeners.get(event)
        if not handles:
            return
        for handle in handles[:]:
            try:
                await handle(payload)
            except Exception:
                logger.exception(f"Error in event handler for {event}: {handle}")

    def effect(self,disposer_fn:Callable):
        if self._disposed:
            raise Exception("Context is disposed")
        self._effect.append(disposer_fn)

        remove = False
        def disposer():
            nonlocal remove
            if remove:
                return
            remove = True
            try:
                self._effect.remove(disposer_fn)
            except ValueError:
                logger.error("Effect disposer not found in context._effect list")
            disposer_fn()

        return disposer

    def unload_all(self):
        shot=self._effect[:]
        self._effect.clear()
        for fn in reversed(shot):
            try:
                fn()
            except Exception:
                pass
        self._disposed=True
        self._listeners.clear()

    async def emit_waterfall(self,event:str,payload):
        handles = self._listeners.get(event)
        if not handles:
            return payload

        async def dispatch(index:int,current):
            if index >= len(handles):
                return current
            async def next_fn(payload):
                return await dispatch(index + 1, payload)
            return await handles[index](current, next_fn)

        return await dispatch(0, payload)

    def set_service(self, name:str, service:Any):
        if self._disposed:
            raise Exception("Context is disposed")
        _MISSING = object()
        old = self._service.get(name, _MISSING)
        self._service[name] = service
        remove = False
        def dispose():
            nonlocal  remove
            if remove:
                return
            remove = True

            try:
                if old is _MISSING:
                    self._service.pop(name)
                else:
                    self._service[name]=old
            except KeyError:
                logger.error(f"Service {name} not found when disposing")

        return dispose

    def get_service(self, name:str):
        try:
            return self._service[name]
        except KeyError:
            raise Exception(f"Service {name} not found")

    def get_optional_service(self, name:str):
        """取可选服务：不存在返回 None 而非抛错（可选依赖语义）。"""
        return self._service.get(name)











