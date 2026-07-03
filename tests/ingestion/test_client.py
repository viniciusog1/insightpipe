"""ONSClient: CKAN resource discovery + CSV download, HTTP mocked with respx."""

import httpx
import pytest
import respx

from insightpipe.ingestion.client import CKAN_PACKAGE_URL, ONSClient, ResourceNotFoundError

CSV_2026_URL = (
    "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/curva-carga-ho/CURVA_CARGA_2026.csv"
)

PACKAGE_PAYLOAD = {
    "success": True,
    "result": {
        "resources": [
            {"format": "PDF", "name": "Dicionário de Dados", "url": "https://x/dic.pdf"},
            {
                "format": "CSV",
                "name": "CurvaCarga-2025",
                "url": "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/curva-carga-ho/CURVA_CARGA_2025.csv",
            },
            {"format": "XLSX", "name": "CurvaCarga-2026", "url": "https://x/CURVA_CARGA_2026.xlsx"},
            {"format": "CSV", "name": "CurvaCarga-2026", "url": CSV_2026_URL},
        ]
    },
}

CSV_BODY = (
    "id_subsistema;nom_subsistema;din_instante;val_cargaenergiahomwmed\n"
    "N;NORTE;2026-01-01 00:00:00;7622.606\n"
)


@respx.mock
async def test_downloads_csv_for_year() -> None:
    respx.get(CKAN_PACKAGE_URL).respond(json=PACKAGE_PAYLOAD)
    respx.get(CSV_2026_URL).respond(text=CSV_BODY)

    async with httpx.AsyncClient() as http:
        client = ONSClient(http)
        text = await client.download_year_csv(2026)

    assert text == CSV_BODY


@respx.mock
async def test_raises_when_year_has_no_csv_resource() -> None:
    respx.get(CKAN_PACKAGE_URL).respond(json=PACKAGE_PAYLOAD)

    async with httpx.AsyncClient() as http:
        client = ONSClient(http)
        with pytest.raises(ResourceNotFoundError, match="1999"):
            await client.download_year_csv(1999)


@respx.mock
async def test_propagates_http_errors() -> None:
    respx.get(CKAN_PACKAGE_URL).respond(status_code=500)

    async with httpx.AsyncClient() as http:
        client = ONSClient(http)
        with pytest.raises(httpx.HTTPStatusError):
            await client.download_year_csv(2026)
