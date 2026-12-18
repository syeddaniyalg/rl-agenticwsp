from data.sources.ag_news import AgNews
from data.sources.base import DataSource
from data.sources.clinc150 import Clinc150
from data.sources.trec import Trec

SOURCES: dict[str, type[DataSource]] = {
    Clinc150.name: Clinc150,
    AgNews.name: AgNews,
    Trec.name: Trec,
}


def get_source(name: str) -> DataSource:
    return SOURCES[name]()
