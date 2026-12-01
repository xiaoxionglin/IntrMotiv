"""Use the original closed-loop actor with the registered route ranking."""
import sys
import native
from order import OrderedRoutes

if __name__ == "__main__":
    if sys.argv[1] != "ordered":
        raise ValueError("Unregistered route policy")
    native.RouteLibrary = OrderedRoutes
    native.run(int(sys.argv[2]), "route", list(map(int, sys.argv[3:])))
