from setuptools import setup, find_packages

setup(
    name="reservoir-sim",
    version="0.1.0",
    description="石油工程多相流渗流有限元模拟系统",
    author="ReservoirSim",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "numpy>=1.21.0",
        "scipy>=1.7.0",
        "vtk>=9.1.0",
        "pyvista>=0.34.0",
        "mpi4py>=3.1.0",
        "PyYAML>=6.0",
    ],
    extras_require={
        "visualization": ["pyvistaqt>=0.7.0", "PyQt5>=5.15.0"],
        "test": ["pytest>=6.2.0"],
    },
    python_requires=">=3.8",
)
