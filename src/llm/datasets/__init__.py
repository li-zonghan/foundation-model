"""Dataset modules, by the dataset name used in data/."""
from .advocacy import Advocacy
from .antidemocratic import Antidemocratic
from .climate2 import Climate2
from .climate3 import Climate3
from .climatellm import ClimateLLM
from .depression import Depression
from .gratitude import Gratitude
from .persuade import Persuade
from .vaccine import Vaccine1, Vaccine2

DATASETS = {dataset.name: dataset for dataset in (
    Depression, Gratitude, Vaccine1, Vaccine2, ClimateLLM, Climate2, Advocacy, Climate3, Persuade, Antidemocratic,
)}
