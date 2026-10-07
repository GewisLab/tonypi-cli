import typer
from .cli.commands import app

__version__ = "0.1.0"
__author__ = "Gewis Lab"
__tagline__ = "For TonyPi"

def main():
    app()

if __name__ == "__main__":
    main()
