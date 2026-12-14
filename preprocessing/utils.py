import json

# Name of the simulated dataset: its group in the simulated HDF5 file (simulation/oracle.py) and its action head.
SIM_DATASET_NAME = "simulated"


def get_settings(settings: str):
    """
    Reads a .json settings file.

        Args:
            settings: str
                path of the file.

        Returns:
            settings: dict
                its content.
    """
    with open(f"{settings}", "r") as file:
        return json.load(file)


def sim_file_name(settings: dict) -> str:
    """
    Name of the simulated-data HDF5 file without extension (the file is {path_data}/{name}.h5, as the OXE files):
    the "data_name_sim" setting, with a trailing ".h5" or ".hdf5" removed.

        Args:
            settings: dict
                the loaded .json config.

        Returns:
            name: str
                file name without extension.
    """
    name = settings["data_name_sim"]
    for suffix in (".hdf5", ".h5"):
        name = name.removesuffix(suffix)
    return name
