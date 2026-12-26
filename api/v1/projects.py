# /api/v1/projects: research projects (a named set of the user's documents).

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends

from api.v1.deps import CurrentUser, current_user
from api.v1.schemas import ProjectIn, ProjectOut
from src.db.repositories import DocumentRepository, ProjectRepository
from src.db.session import session_scope

router = APIRouter(prefix="/projects", tags=["projects"])


def _out(project) -> ProjectOut:
    return ProjectOut(
        id=project.id,
        name=project.name,
        description=project.description,
        created_at=project.created_at,
        document_ids=[d.id for d in project.documents],
    )


@router.post("", response_model=ProjectOut, status_code=201)
def create(body: ProjectIn, user: CurrentUser = Depends(current_user)):
    with session_scope() as s:
        docs = DocumentRepository(s)
        # Only the user's own documents can be put in a project
        chosen = [docs.get_owned(i, user.id) for i in dict.fromkeys(body.document_ids)]
        return _out(ProjectRepository(s).create(user.id, body.name, body.description, chosen))


@router.get("", response_model=list[ProjectOut])
def list_projects(user: CurrentUser = Depends(current_user)):
    with session_scope() as s:
        return [_out(p) for p in ProjectRepository(s).list_owned(user.id)]


@router.delete("/{project_id}", status_code=204)
def delete(project_id: uuid.UUID, user: CurrentUser = Depends(current_user)):
    with session_scope() as s:
        projects = ProjectRepository(s)
        projects.delete(projects.get_owned(project_id, user.id))
