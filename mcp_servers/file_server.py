from pathlib import Path
from mcp.server.fastmcp import FastMCP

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


@mcp.tool()
def list_files(sub_dir: str = "") -> list[str]:
    """workspace 디렉터리(또는 지정한 하위 폴더) 내의 파일 및 폴더 목록을 조회합니다."""
    target_dir = _resolve_safe_path(sub_dir)
    if not target_dir.exists() or not target_dir.is_dir():
        return [f"오류: '{sub_dir}' 디렉터리를 찾을 수 없습니다."]

    items = []
    for item in sorted(target_dir.iterdir()):
        rel = item.relative_to(WORKSPACE_DIR).as_posix()
        items.append(f"{rel}/" if item.is_dir() else rel)
    return items if items else ["(빈 폴더입니다)"]


@mcp.tool()
def read_file(file_path: str) -> str:
    """workspace 내부 텍스트 파일의 전체 내용을 읽습니다."""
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
    target_dir = _resolve_safe_path(sub_dir)
    if not target_dir.exists() or not target_dir.is_dir():
        return [f"오류: '{sub_dir}' 디렉터리를 찾을 수 없습니다."]

    matches = []
    for file_path in target_dir.rglob("*"):
        if not file_path.is_file():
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


if __name__ == "__main__":
    # 로컬 MCP 표준 연결 방식인 stdio로 서버 실행
    mcp.run(transport="stdio")