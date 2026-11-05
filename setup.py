"""Installation script for the 'uwrlmjlab' python package."""

from setuptools import setup, find_packages

# Minimum dependencies required prior to installation
INSTALL_REQUIRES = [
    "mjlab==1.6.0",
]

# Installation operation
setup(
    name="uwrlmjlab",
    packages=find_packages(include=["src", "src.*", "sim2sim", "sim2sim.*"]),
    package_data={
        "src.assets.robots.tpout": ["urdf/*.urdf", "meshes/*.STL", "meshes/*.obj", "xmls/*.xml"],
        "src.assets.robots.w1w": ["urdf/*.urdf", "meshes/*.STL", "xmls/*.xml"],
    },
    version="0.0.1",
    install_requires=INSTALL_REQUIRES,
)
