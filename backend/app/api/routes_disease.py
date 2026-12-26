from __future__ import annotations

from fastapi import APIRouter, Depends

from app.deps import Services, get_services
from app.models.schemas import DiseaseInfo, ErrorResponse
from app.utils.errors import AppError

router = APIRouter(tags=["Disease information"])


@router.get("/diseases", response_model=list[DiseaseInfo], summary="Information for all supported prediction classes")
def list_diseases(services: Services = Depends(get_services)):
    return services.diseases.all()


@router.get("/disease/{disease_name}", response_model=DiseaseInfo, responses={404: {"model": ErrorResponse}},
            summary="Class information by key or name (e.g. 'blast', 'Healthy', 'Leaf Smut')")
def get_disease(disease_name: str, services: Services = Depends(get_services)):
    info = services.diseases.get(disease_name)
    if info is None:
        raise AppError(404, "DISEASE_NOT_FOUND", f"No information found for '{disease_name[:60]}'.")
    return info
