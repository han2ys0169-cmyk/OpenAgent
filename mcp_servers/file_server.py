from pathlib import Path
from mcp.server.fastmcp import FastMCP
from backend.supabase_store import get_supabase_store

# 프로젝트 루트 기준 workspace 폴더 경로 설정
BASE_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = (BASE_DIR / "workspace").resolve()
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

# FastMCP 서버 인스턴스 생성
mcp = FastMCP("OpenAgent-FileServer")


def _resolve_safe_path(relative_path: str = "") -> Path:
    """workspace 디렉터리 내부 경로인지 검증하여 최소 권한(샌드박스)을 보장합니다."""
    target = (WORKSPACE_DIR / relative_path).resolve()
    if target != WORKSPACE_DIR and WORKSPACE_DIR not in target.parents:
        raise ValueError(f"접근 권한 오류: workspace 외부 경로에는 접근할 수 없습니다 ({relative_path})")
    return target


def _remote_path(relative_path: str = "") -> str:
    """Validate a workspace path and return its bucket-relative object path."""
    target = _resolve_safe_path(relative_path)
    if target == WORKSPACE_DIR:
        return ""
    return target.relative_to(WORKSPACE_DIR).as_posix()


def _remote_entry(store, path: str) -> dict | None:
    if not path:
        return None
    parent, _, name = path.rpartition("/")
    return next(
        (entry for entry in store.list_entries(parent) if entry.get("name") == name),
        None,
    )


def _remote_is_folder(entry: dict) -> bool:
    return entry.get("id") is None and not entry.get("metadata")


@mcp.tool()
def list_files(sub_dir: str = "") -> list[str]:
    """workspace 디렉터리(또는 지정한 하위 폴더) 내의 파일 및 폴더 목록을 조회합니다."""
    store = get_supabase_store()
    if store is not None:
        relative_dir = _remote_path(sub_dir)
        if relative_dir:
            entry = _remote_entry(store, relative_dir)
            if entry is None or not _remote_is_folder(entry):
                return [f"오류: '{sub_dir}' 디렉터리를 찾을 수 없습니다."]
        entries = store.list_entries(relative_dir)
        items = [
            f"{relative_dir + '/' if relative_dir else ''}{entry['name']}"
            + ("/" if _remote_is_folder(entry) else "")
            for entry in entries
            if entry.get("name")
        ]
        return sorted(items) if items else ["(빈 폴더입니다)"]

    target_dir = _resolve_safe_path(sub_dir)
    if not target_dir.exists() or not target_dir.is_dir():
        return [f"오류: '{sub_dir}' 디렉터리를 찾을 수 없습니다."]

    items = []
    for item in sorted(target_dir.iterdir()):
        try:
            item.resolve().relative_to(WORKSPACE_DIR)
        except ValueError:
            # Do not expose paths that escape the workspace through symlinks.
            continue
        rel = item.relative_to(WORKSPACE_DIR).as_posix()
        items.append(f"{rel}/" if item.is_dir() else rel)
    return items if items else ["(빈 폴더입니다)"]


@mcp.tool()
def read_file(file_path: str) -> str:
    """workspace 내부 텍스트 파일의 전체 내용을 읽습니다."""
    store = get_supabase_store()
    if store is not None:
        relative_path = _remote_path(file_path)
        entry = _remote_entry(store, relative_path)
        if entry is None or _remote_is_folder(entry):
            return f"오류: '{file_path}' 파일을 찾을 수 없습니다."
        try:
            return store.read_file_bytes(relative_path).decode("utf-8")
        except UnicodeDecodeError:
            return f"오류: '{file_path}'는 텍스트(UTF-8) 파일이 아니어서 읽을 수 없습니다."
        except Exception:
            return f"오류: '{file_path}' 파일을 읽지 못했습니다. Supabase 연결을 확인해 주세요."

    target_file = _resolve_safe_path(file_path)
    if not target_file.exists() or not target_file.is_file():
        return f"오류: '{file_path}' 파일을 찾을 수 없습니다."

    try:
        return target_file.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"오류: '{file_path}'는 텍스트(UTF-8) 파일이 아니어서 읽을 수 없습니다."


@mcp.tool()
def search_files(keyword: str, sub_dir: str = "") -> list[str]:
    """workspace 내부 텍스트 파일들에서 특정 키워드가 포함된 파일과 줄 번호를 검색합니다."""
    store = get_supabase_store()
    if store is not None:
        relative_dir = _remote_path(sub_dir)
        if relative_dir:
            entry = _remote_entry(store, relative_dir)
            if entry is None or not _remote_is_folder(entry):
                return [f"오류: '{sub_dir}' 디렉터리를 찾을 수 없습니다."]
        matches = []
        for relative_file in store.walk_files(relative_dir):
            try:
                content = store.read_file_bytes(relative_file).decode("utf-8")
                for line_no, line in enumerate(content.splitlines(), start=1):
                    if keyword.lower() in line.lower():
                        matches.append(f"{relative_file}:{line_no} -> {line.strip()}")
            except (UnicodeDecodeError, OSError):
                continue
            except Exception:
                continue
        return matches if matches else [f"'{keyword}'와 일치하는 검색 결과가 없습니다."]

    target_dir = _resolve_safe_path(sub_dir)
    if not target_dir.exists() or not target_dir.is_dir():
        return [f"오류: '{sub_dir}' 디렉터리를 찾을 수 없습니다."]

    matches = []
    for file_path in target_dir.rglob("*"):
        if not file_path.is_file():
            continue
        try:
            file_path.resolve().relative_to(WORKSPACE_DIR)
        except ValueError:
            # rglob yields symlinked files; reading one could disclose an
            # arbitrary file outside the workspace.
            continue
        try:
            content = file_path.read_text(encoding="utf-8")
            for line_no, line in enumerate(content.splitlines(), start=1):
                if keyword.lower() in line.lower():
                    rel = file_path.relative_to(WORKSPACE_DIR).as_posix()
                    matches.append(f"{rel}:{line_no} -> {line.strip()}")
        except UnicodeDecodeError:
            continue

    return matches if matches else [f"'{keyword}'와 일치하는 검색 결과가 없습니다."]


@mcp.tool()
def write_file(file_path: str, content: str) -> str:
    """Create a UTF-8 text file or replace its entire content inside workspace."""
    store = get_supabase_store()
    if store is not None:
        relative_path = _remote_path(file_path)
        if not relative_path:
            return "오류: workspace 루트는 파일 경로로 사용할 수 없습니다."
        existing = _remote_entry(store, relative_path)
        if existing is not None and _remote_is_folder(existing):
            return f"오류: '{file_path}'는 디렉터리이므로 파일로 쓸 수 없습니다."
        try:
            store.write_file_bytes(relative_path, content.encode("utf-8"))
        except Exception:
            return f"오류: '{file_path}' 파일을 저장하지 못했습니다. Supabase 연결을 확인해 주세요."
        return f"'{file_path}' 파일을 저장했습니다."

    target_file = _resolve_safe_path(file_path)
    if target_file == WORKSPACE_DIR:
        return "오류: workspace 루트는 파일 경로로 사용할 수 없습니다."
    if target_file.exists() and target_file.is_dir():
        return f"오류: '{file_path}'는 디렉터리이므로 파일로 쓸 수 없습니다."

    try:
        target_file.parent.mkdir(parents=True, exist_ok=True)
        target_file.write_text(content, encoding="utf-8")
    except OSError as exc:
        return f"오류: '{file_path}' 파일을 저장하지 못했습니다 ({exc})."
    return f"'{file_path}' 파일을 저장했습니다."


@mcp.tool()
def edit_file(file_path: str, target_text: str, replacement_text: str) -> str:
    """Replace matching text in a UTF-8 file inside workspace."""
    store = get_supabase_store()
    if store is not None:
        relative_path = _remote_path(file_path)
        entry = _remote_entry(store, relative_path)
        if entry is None or _remote_is_folder(entry):
            return f"오류: '{file_path}' 파일을 찾을 수 없습니다."
        if not target_text:
            return "오류: 바꿀 대상 텍스트(target_text)는 비어 있을 수 없습니다."
        try:
            original = store.read_file_bytes(relative_path).decode("utf-8")
        except UnicodeDecodeError:
            return f"오류: '{file_path}'는 텍스트(UTF-8) 파일이 아니어서 수정할 수 없습니다."
        except Exception:
            return f"오류: '{file_path}' 파일을 읽지 못했습니다. Supabase 연결을 확인해 주세요."
        if target_text not in original:
            return f"오류: '{file_path}'에서 바꿀 텍스트를 찾지 못했습니다."
        try:
            store.write_file_bytes(
                relative_path,
                original.replace(target_text, replacement_text).encode("utf-8"),
            )
        except Exception:
            return f"오류: '{file_path}' 파일을 수정하지 못했습니다. Supabase 연결을 확인해 주세요."
        return f"'{file_path}' 파일에서 일치하는 텍스트를 수정했습니다."

    target_file = _resolve_safe_path(file_path)
    if not target_file.exists() or not target_file.is_file():
        return f"오류: '{file_path}' 파일을 찾을 수 없습니다."
    if not target_text:
        return "오류: 바꿀 대상 텍스트(target_text)는 비어 있을 수 없습니다."

    try:
        original = target_file.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return f"오류: '{file_path}'는 텍스트(UTF-8) 파일이 아니어서 수정할 수 없습니다."
    except OSError as exc:
        return f"오류: '{file_path}' 파일을 읽지 못했습니다 ({exc})."

    if target_text not in original:
        return f"오류: '{file_path}'에서 바꿀 텍스트를 찾지 못했습니다."

    updated = original.replace(target_text, replacement_text)
    try:
        target_file.write_text(updated, encoding="utf-8")
    except OSError as exc:
        return f"오류: '{file_path}' 파일을 수정하지 못했습니다 ({exc})."
    return f"'{file_path}' 파일에서 일치하는 텍스트를 수정했습니다."


@mcp.tool()
def delete_file(file_path: str) -> str:
    """Delete a file inside workspace; directories cannot be deleted."""
    store = get_supabase_store()
    if store is not None:
        relative_path = _remote_path(file_path)
        entry = _remote_entry(store, relative_path)
        if entry is None:
            if store.list_entries(relative_path):
                return f"오류: '{file_path}'는 디렉터리입니다. 디렉터리 삭제는 허용되지 않습니다."
            return f"오류: '{file_path}' 파일을 찾을 수 없습니다."
        if _remote_is_folder(entry):
            return f"오류: '{file_path}'는 디렉터리입니다. 디렉터리 삭제는 허용되지 않습니다."
        try:
            store.delete_file(relative_path)
        except Exception:
            return f"오류: '{file_path}' 파일을 삭제하지 못했습니다. Supabase 연결을 확인해 주세요."
        return f"'{file_path}' 파일을 삭제했습니다."

    target_file = _resolve_safe_path(file_path)
    if not target_file.exists():
        return f"오류: '{file_path}' 파일을 찾을 수 없습니다."
    if target_file.is_dir():
        return f"오류: '{file_path}'는 디렉터리입니다. 디렉터리 삭제는 허용되지 않습니다."

    try:
        target_file.unlink()
    except OSError as exc:
        return f"오류: '{file_path}' 파일을 삭제하지 못했습니다 ({exc})."
    return f"'{file_path}' 파일을 삭제했습니다."


if __name__ == "__main__":
    # 로컬 MCP 표준 연결 방식인 stdio로 서버 실행
    mcp.run(transport="stdio")
