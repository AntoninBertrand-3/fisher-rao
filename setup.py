from setuptools import setup, find_packages

setup(
    name="fisher-rao",
    version="0.1.0",
    packages=find_packages(include=["fisher_rao", "fisher_rao.*"]),
    install_requires=[
        "numpy",
        "scipy"
    ],
)
