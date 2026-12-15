from importlib import import_module
from inspect import isawaitable


def load_backend(spec):
    module, separator, attribute = spec.partition(":")
    if not separator or not module or not attribute:
        raise ValueError("backend must be an importable module:attribute")
    backend = getattr(import_module(module), attribute)
    if not callable(backend):
        raise TypeError(f"backend is not callable: {spec}")
    return backend


async def invoke(function, *args):
    from asyncio import to_thread

    result = await to_thread(function, *args)
    if isawaitable(result):
        return await result
    return result
