"""Python reads a file with this name before anything else. It waits until the script imports PyTorch, then the card is pretended."""
import importlib.util
import sys


class Wait:
    def find_spec(self, name, path=None, target=None):
        if name != "torch":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec("torch")
        if spec:
            load = spec.loader.exec_module

            def then(module):
                load(module)
                import pretended
                pretended.install()
            spec.loader.exec_module = then
        return spec


sys.meta_path.insert(0, Wait())
