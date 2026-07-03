"""HTTP client for the ONS open data portal (CKAN) — curva-carga dataset."""

from typing import Any

import httpx

CKAN_PACKAGE_URL = "https://dados.ons.org.br/api/3/action/package_show?id=curva-carga"


class ResourceNotFoundError(Exception):
    pass


class ONSClient:
    def __init__(self, http: httpx.AsyncClient) -> None:
        self._http = http

    async def download_year_csv(self, year: int) -> str:
        """Return the raw CSV content for one year of hourly load data."""
        url = await self._csv_url_for_year(year)
        response = await self._http.get(url)
        response.raise_for_status()
        return response.text

    async def _csv_url_for_year(self, year: int) -> str:
        response = await self._http.get(CKAN_PACKAGE_URL)
        response.raise_for_status()
        resources: list[dict[str, Any]] = response.json()["result"]["resources"]

        for resource in resources:
            if resource.get("format") == "CSV" and str(year) in resource.get("name", ""):
                return str(resource["url"])

        raise ResourceNotFoundError(f"no CSV resource found for year {year}")
