# Supabase 설정

이 프로젝트는 로컬 환경에서 기존 파일 저장을 계속 사용합니다. `SUPABASE_URL`과
`SUPABASE_SECRET_KEY`가 설정되면 대화·실행 기록은 Supabase 데이터베이스에,
MCP 파일 도구의 workspace 파일은 `openagent-workspace` 버킷에 저장합니다.

## 1. 데이터베이스 테이블 만들기

Supabase 대시보드에서 프로젝트를 연 뒤 **SQL Editor → New query**를 선택합니다.
저장소의 [`schema.sql`](schema.sql) 내용을 붙여넣고 **Run**을 눌러 다음 테이블을
만듭니다.

- `chat_messages`: 대화 메시지와 UI 메타데이터
- `benchmark_logs`: 에이전트 요청, 호출 도구, 실행 시간

## 2. Storage 버킷

Storage에 `openagent-workspace`라는 이름의 **비공개** 버킷이 있어야 합니다.
이미 다른 이름으로 버킷을 만들었다면 Streamlit Secrets에
`SUPABASE_STORAGE_BUCKET`을 그 이름으로 설정할 수 있습니다.

## 3. Streamlit Cloud Secrets

앱의 **Settings → Secrets**에 다음 값을 최상위 TOML 항목으로 추가합니다.

```toml
GEMINI_API_KEY = "실제 Gemini API 키"
GEMINI_MODEL = "gemini-3.8-flash"
APP_PASSWORD = "앱 로그인 비밀번호"
SUPABASE_URL = "https://프로젝트참조값.supabase.co"
SUPABASE_SECRET_KEY = "sb_secret_..."
SUPABASE_STORAGE_BUCKET = "openagent-workspace"
```

`SUPABASE_SECRET_KEY`는 서버 전용 권한 키입니다. GitHub, 코드, 채팅에 넣지 말고
Streamlit Cloud Secrets에만 저장합니다. 값을 저장한 뒤 앱을 재시작합니다.

## 데이터 이전

원격 버킷이 비어 있고 저장소의 `workspace/`에 기본 텍스트 파일이 있으면 앱의
사이드바에서 **저장소의 기본 workspace 파일 가져오기** 버튼으로 한 번 복사할 수
있습니다. 이 작업은 사용자가 버튼을 눌렀을 때만 실행됩니다.

로컬 `database/chat_history.json`이나 로컬 실행 CSV는 자동 업로드하지 않습니다.
