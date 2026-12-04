import math


class Value:
    """Skalar, który pamięta, z czego powstał, i umie policzyć swoje pochodne."""

    def __init__(self, data, _children=(), _op=""):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    # --- PRZYKŁAD (gotowy) ---------------------------------------------
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            # Lokalna pochodna dodawania = 1, więc gradient przechodzi bez zmian.
            # Używamy +=, bo ten sam węzeł może być użyty w grafie kilka razy.
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    # --- TODO 1 ----------------------------------------------------------
    def backward(self):
        """Propagacja wsteczna od tego węzła.
        1. Zbuduj listę węzłów w kolejności topologicznej (DFS po _prev).
        2. Ustaw self.grad = 1.0 (dy/dy = 1).
        3. Wywołaj _backward() każdego węzła w ODWROTNEJ kolejności.
        """
        raise NotImplementedError("TODO 1: backward")

    # --- TODO 2 ----------------------------------------------------------
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            # Reguła łańcuchowa: grad += (lokalna pochodna) * out.grad
            raise NotImplementedError("TODO 2: mnożenie")

        out._backward = _backward
        return out

    # --- TODO 3 ----------------------------------------------------------
    def __pow__(self, k):
        assert isinstance(k, (int, float)), "obsługujemy tylko potęgi stałe"
        out = Value(self.data**k, (self,), f"**{k}")

        def _backward():
            raise NotImplementedError("TODO 3: potęgowanie")

        out._backward = _backward
        return out

    # --- TODO 4 ----------------------------------------------------------
    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            # Podpowiedź: pochodną tanh da się wyrazić przez samo t.
            raise NotImplementedError("TODO 4: tanh")

        out._backward = _backward
        return out

    # --- Operacje pochodne (gotowe, działają po zrobieniu TODO 2 i 3) -----
    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + (-other)

    def __truediv__(self, other):
        return self * other**-1

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __rsub__(self, other):
        return other + (-self)

    def __rtruediv__(self, other):
        return other * self**-1
