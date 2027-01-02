<div align="center">

# 주간 AI 기술 블로그 다이제스트

**그 주의 AI/ML 엔지니어링 블로그 글을 골라 요약해 메일로 보내 주는 자동화 뉴스레터.**

Amazon Bedrock 기반(필터 모델과 작성 모델을 나눠 사용) · AWS 위에서 CDK로 정의·오케스트레이션.

[![CI](https://github.com/bits-bytes-nn/tech-digest/actions/workflows/ci.yml/badge.svg)](https://github.com/bits-bytes-nn/tech-digest/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![AWS CDK](https://img.shields.io/badge/IaC-AWS%20CDK-orange)
![Bedrock](https://img.shields.io/badge/LLM-Amazon%20Bedrock-green)

[English README](./README.md) · [운영 가이드](./docs/operations.md) · [설계 문서](./docs/design.md)

![뉴스레터 미리보기](./app/assets/newsletter.png)

</div>

---

## 주요 기능

- **AI 기반 큐레이션**. Amazon Bedrock의 필터 모델이 글마다 관련성을 점수로 매기고,
  Claude가 여러 섹션으로 구조화된 요약을 씁니다.
- **다중 소스 집계**. 약 15개 기술 블로그(AWS, Google, Meta, Microsoft, NVIDIA 등)에서
  글을 모읍니다. HTML 스크레이퍼 하나를 빼면 모두 RSS로 읽습니다. 요청마다 SSRF 가드를
  거치고, 소스별 헬스를 추적합니다.
- **콘텐츠 품질 게이트**. 본문이 너무 빈약한 글은 LLM에 닿기 *전에* 걸러내, 빈
  껍데기 글이 다이제스트에 실리지 않게 합니다.
- **훑어볼 수 있는 카드**. 카드마다 핵심을 한 문장으로 먼저 제시하고 읽는 시간을
  표시하며, 관련도가 가장 높은 글이 맨 앞에 옵니다.
- **클립 예산 인식**. 메일 클라이언트는 약 100KB를 넘는 본문을 잘라냅니다. 요약
  분량 예산과 템플릿 마크업 무게를 함께 조율해 그 아래로 유지하고, 잘릴 크기라면
  빌드가 경고합니다.
- **크롤 헬스 모니터링**. 모든 소스의 페치 상태를 추적하다가 소스가 실패하거나
  **걸러낼 것을 아무것도 내놓지 못하면** 알림을 띄웁니다. 이전한 피드나 깨진
  스크레이퍼는 조용한 블로그와 겉보기가 같고, 정상적인 주에도 소스 대부분은 새 글이 없기
  때문입니다. 조용한 블로그로는 알림이 가지 않고, AWS 송신 IP에서 늘 실패하는 소스는
  허용 목록으로 빼서 알림이 오면 늘 손쓸 일이 있게 합니다.
- **관리형 인프라**. EC2 스팟을 먼저 쓰고 온디맨드로 넘어가는 AWS Batch 위에서 돌아가며,
  EventBridge로 스케줄링하고 AWS CDK로 코드화합니다.
- **이메일 템플릿**. 다크모드, 소스별 로고, 점수 배지, 캡션 달린 이미지를 갖춘
  반응형 HTML 템플릿을 Amazon SES로 전달합니다.
- **멱등한 발송**. 호마다 어떤 수신자에게 전달됐는지를 S3 원장에 기록하므로, 재시도된
  실행(스팟 회수, OOM 등)이 같은 호를 두 번 보내지 않고 아직 못 받은 독자에게만
  보냅니다.
- **추측이 아니라 측정**. 프롬프트와 모델은 근거를 보고 바꿉니다. 지난 주의 실제 후보를 다시
  채점해 라인업이 어떻게 달라지는지 보고, 두 가지 요약을 원문과 대조해 이름을 가리고 비교합니다.
- **재현 가능한 빌드**. 베이스 이미지를 digest로 고정하고, 전이 의존성을 포함한 모든 Python
  의존성을 `uv.lock`으로 고정합니다. CI와 이미지가 해시까지 같은 패키지를 설치하므로 **테스트가
  실제 배포되는 버전을 검증**합니다.
- **단계별 비용 추적**. 온디맨드 Bedrock에는 태그를 붙일 리소스가 없으므로, 태그가 달린
  애플리케이션 추론 프로파일로 호출하고 파이프라인 단계별 토큰 사용량을 로깅합니다.

---

## 동작 방식

**AWS 아키텍처** (인프라와 데이터 흐름):

![AWS 아키텍처 다이어그램](./docs/diagrams/aws-architecture.png)

**처리 파이프라인** (수집에서 전달까지):

![처리 파이프라인 다이어그램](./docs/diagrams/pipeline-flow.png)

---

## 아키텍처

### 핵심 구성 요소

`app/` 아래 코드는 세 계층으로 나뉩니다. `domain/`은 입출력이 없는 규칙, `application/`은
`application/ports.py`의 인터페이스만 보고 작성한 서비스, `adapters/`는 Bedrock·AWS·웹·템플릿을
호출하는 코드입니다. 의존은 안쪽으로만 향하고, `main.py`가 계층을 연결하며,
import-linter 계약(`make imports`)이 이 규칙을 검사합니다([design.md](./docs/design.md#계층과-의존-방향)).

| 모듈 | 책임 |
| --- | --- |
| `adapters/feeds.py` | RSS 파싱 + HTML 스크레이핑(BeautifulSoup4), 소스별 헬스 추적 |
| `application/select.py` | 콘텐츠 게이트 → 관련성 필터 → 상한을 지킨 라인업과 동점 편집 순위. 게이트와 상한을 뺀 단계는 Bedrock 호출 |
| `application/write.py` | 초안 → 원문 대조 → 축약, 이미지 확인 |
| `adapters/bedrock.py` | Bedrock 모델 역량 레지스트리 + LangChain 채팅 모델 생성, 비용 귀속 프로파일 |
| `adapters/rendering.py` | Jinja2 기반 HTML 생성(반응형, 다크모드, 현지화, 크기 검사) |
| `adapters/aws.py` | S3, SES, SNS, SSM, Batch 연동 |

### 파이프라인

```
collect → gate → filter → rank → summarize → greet → render → deliver
```

### 인프라

- **Batch**. 파이프라인 컨테이너를 EC2에서 돌립니다. 스팟을 먼저 쓰고 온디맨드로 넘어갑니다.
- **EventBridge**. 정해진 일정에 실행합니다(템플릿 기본값: 금요일 01:00 UTC, prod는 토요일).
- **S3**. 수신자 목록, 생성된 뉴스레터, 전달 원장을 보관합니다(stage 설정은 이미지에 들어갑니다).
- **CloudWatch**. 실행이 없는 주, 떨어진 예약 트리거, 배달되지 못한 실패 알림에 경보를 걸고, 선택적으로
  월 예산과 비용 이상 탐지를 둡니다.
- **SSM Parameter Store**. LangChain API 키(직접 넣는 SecureString)와 Batch 큐/정의 이름을
  저장합니다.
- **SES**로 뉴스레터를 전달하고, **SNS**로는 문제가 있을 때만 알림을 보냅니다.
- **Bedrock(us-west-2)**. 필터 모델(관련성 판정, 동점 편집 순위), 작성 모델(요약, 원문 대조, 축약), 작은
  모델(인사말, 제목 Title Case, 출력 복구)을 씁니다. 모델 이름은
  [`config-template.yaml`](./app/configs/config-template.yaml)에만 적습니다. 호출은 Bedrock Runtime의
  Converse API로 합니다. [`app/domain/constants.py`](./app/domain/constants.py)의 `LanguageModelId`
  카탈로그에 있는 모델은 OpenAI GPT-6 모델을 포함해 스테이지별로 골라 쓸 수 있습니다.

---

## 기술 스택

- **언어 / IaC:** Python 3.12+, AWS CDK, Docker
- **AI:** Amazon Bedrock, LangChain
- **스크레이핑:** Feedparser, BeautifulSoup4
- **렌더링 / 설정:** Jinja2, Pydantic, YAML

---

## 설정

`app/configs/config-template.yaml`을 `app/configs/config-{stage}.yaml`(예: `config-dev.yaml`)로
복사하고 `s3_bucket_name`과 `sender`를 채우세요. 모든 키의 설명은 템플릿에 있습니다. 아래는
자주 바꾸는 키만 발췌한 것이고, 최상위 네 섹션은
[`app/configs/config.py`](./app/configs/config.py)의 Pydantic 모델에 대응합니다.

```yaml
resources:
  project_name: tech-digest
  stage: dev
  cron_expression: "cron(0 1 ? * 6 *)"   # 금요일 01:00 UTC(EventBridge는 1 = 일요일)

scraping:
  min_content_length: 600                # 이보다 빈약한 글은 제외(가시 텍스트 문자 수)
  expected_flaky_urls: []                # 실패를 리포트만 하고 알림은 띄우지 않을 URL 일부
  rss_urls:
    - "https://aws.amazon.com/blogs/machine-learning/feed/"
    - "https://www.amazon.science/index.rss"

summarization:
  # 모델 ID 세 개는 config-template.yaml 참고
  min_score: 0.75                        # 이 점수 이상인 글만 유지
  max_posts: 3                           # 5로 올리려면 KO 예산을 약 4,000자로 조여야 함
  max_per_source: 2                      # 소스 다양성 캡(선택). 빈 자리는 랭크 순으로
                                         # 다시 채우므로 발행 편수는 줄지 않음
  # max_per_product: 1                   # 필터가 붙인 제품별 같은 캡(선택). 모든 글이
                                         # 한 소스에서 오는 다이제스트용
  editorial_ranking: true                # 컷에 걸친 동점 글을 한 번의 호출로 순서 매김
  review_summaries: true                 # 완성된 요약을 원문과 한 번 더 대조

newsletter:
  sender: "your-verified-sender@example.com"
  header_title: "Weekly AI Tech Blog Digest"
```

> 모델 ID는 [`app/domain/constants.py`](./app/domain/constants.py)의 `LanguageModelId`
> 카탈로그에서 가져다 씁니다.

---

## 사용법

### 첫 배포

[uv](https://docs.astral.sh/uv/), Docker, Node.js, 로그인한 GitHub CLI(`gh`), S3 버킷이 있는 AWS 계정이
필요합니다.

1. stage 설정을 채웁니다([설정](#설정)). `profile_name`은 로컬 스크립트가 쓰는 AWS 프로파일입니다.
   `vpc_id`와 `subnet_ids`를 비우면 스택이 VPC와 NAT 게이트웨이를 만들고, NAT는 시간 단위로
   과금됩니다.
2. 계정과 리전마다 한 번
   `CONFIG_FILE_SUFFIX=<stage> npx aws-cdk@2.1139.0 bootstrap --profile <aws-profile>`을 실행합니다.
3. Amazon SES에서 발신 주소나 그 도메인을 검증합니다. 새 SES 계정은 샌드박스라서 프로덕션
   액세스를 신청하기 전에는 검증한 주소로만 보냅니다.
4. Bedrock 리전에서 설정한 모델 세 개의 사용 권한을 얻습니다.
5. 아래대로 배포한 뒤, 발신 주소로 온 SNS 구독 확인 메일을 승인합니다. 그 전에는 알림이 오지
   않습니다.
6. 독자 주소를 한 줄에 하나씩 적어
   `s3://<bucket>/<s3_prefix>/recipients/recipients-<stage>.txt`로 올립니다.
7. 스케줄이 목록 전체에 보내기 전에 `--recipients`로 [자신에게 먼저 보내 봅니다](#로컬-실행).
   실행 누락 경보는 첫 정기 실행까지 켜져 있습니다
   ([operations.md](./docs/operations.md#실행-누락-경보를-처음-만들-때)).

### 인프라 배포

```bash
# deploy_infra.py는 CDK 앱이라 합성만 하고 AWS를 호출하지 않습니다.
# `make deploy`는 main에 있고 CI를 통과한 커밋만 프로파일의 계정에 배포합니다.
# LangSmith 트레이싱을 쓰려면 resources.langchain_tracing을 켜고, 키를 SSM SecureString
# /<project>/<stage>/langchain-api-key로 직접 넣습니다.
make deploy STAGE=dev PROFILE=<aws-profile>
make deploy STAGE=prod PROFILE=<aws-profile>
uv run python scripts/put_inference_profiles.py --stage dev   # 계정/스테이지마다 한 번
# --all-models: 레지스트리의 모든 모델에 만들어 두면 모델을 바꿔도 바로 태그가 붙습니다
```

### Bedrock 비용 귀속

온디맨드 Bedrock 호출에는 태그를 붙일 리소스가 없으므로, `scripts/put_inference_profiles.py`가
설정된 모델마다(`--all-models`면 레지스트리의 모델마다) `Project`/`Stage` 태그를 단 애플리케이션 추론 프로파일을 만들고 모델 해석 시
이를 우선합니다. 프로파일이 없으면 시스템 정의 ID를 씁니다. 모든 호출은 단계별로
`LLM usage stage=... model=... input=... output=...`를 로그로 남깁니다.

- Billing → 비용 할당 태그에서 `Project` 태그를 활성화해야 Cost Explorer에 나타납니다(최대
  24시간, 소급 적용 안 됨).

### 로컬 실행

```bash
# 잠금 파일대로 환경 설치(uv. 개발 도구와 CDK 포함)
make install

# 환경 구성
cp .env.template .env        # 복사한 뒤 .env 편집

# 특정 주차의 다이제스트 생성·발송
uv run python -m app.main --end-date <last-saturday> --recipients you@example.com

# 또는 Batch 잡으로 제출
uv run python -m app.run_batch --stage dev --end-date <last-saturday> --recipients you@example.com
```

`--recipients`는 지정한 주소로만 보내고 전달 원장을 읽지도 쓰지도 않습니다. 유효한 주소가
하나도 없으면 `run_batch.py`는 전체 수신자 목록으로 넘어가지 않고 오류로 종료합니다.

## 개발

```bash
make install                 # uv sync --frozen --extra dev와 pre-commit 훅 설치
make check                   # CI 게이트: 잠금 파일, ruff, mypy, 임포트 계약,
                             # 커버리지를 포함한 오프라인 테스트, 필터 평가 드라이런
make lock                    # pyproject.toml의 의존성을 고친 뒤

# 요약의 프롬프트나 모델 변경을 판정(write와 judge는 비용 발생): 발행한 글을 두 가지로 요약해
# 원문과 대조하고 이름을 가려 비교합니다.
uv run python scripts/compare_summaries.py collect
uv run python scripts/compare_summaries.py write --label before   # 그다음 수정
uv run python scripts/compare_summaries.py write --label after
uv run python scripts/compare_summaries.py judge before after

# 필터 평가셋: 무료 드라이런(CI가 실행), 또는 실제 호출(비용 발생). 실제 호출의 기준은
# 앵커 준수 99% 이상, min_score 결정 90% 이상, 포함 주제 재현율 75% 이상입니다.
# --model로 다른 필터 모델을 같은 평가셋에서 비교할 수 있습니다.
uv run python scripts/eval_filtering.py --eval-set amazon
uv run python scripts/eval_filtering.py --eval-set amazon --live --stage prod

# 필터 루브릭 수정을 라벨 없이 실제 후보로 판단: 최근 몇 주의 후보를 고정하고 수정 전후로
# 채점한 뒤(비용 발생), 라인업이 바뀐 글을 확인합니다. 전체 절차는 스크립트 docstring에 있습니다.
uv run python scripts/replay_filter.py collect --stage prod --weeks 6
uv run python scripts/replay_filter.py score --stage prod --label before   # 그다음 수정
uv run python scripts/replay_filter.py score --stage prod --label after
uv run python scripts/replay_filter.py compare --stage prod before after
```

의존성은 `pyproject.toml` 한 곳에 선언합니다. `uv.lock`이 버전을 고정하고, 이미지는 그 내보내기인
`app/requirements.lock`(해시 포함)을 설치합니다. CI는 `main`으로 가는 푸시, 모든 풀 리퀘스트, 주간
일정에서 `make check`, `cdk synth`, 오프라인 임포트 검사를 포함한 Docker 빌드,
gitleaks 검사를 실행합니다([`ci.yml`](./.github/workflows/ci.yml)). `audit.yml`은
의존성의 알려진 취약점을 검사하고, `workflow-lint.yml`은 actionlint를 돌립니다.

---

## 문서

- [docs/design.md](./docs/design.md): 구조와 경계, 그렇게 만든 이유.
- [docs/operations.md](./docs/operations.md): 배포, 알람, 운영 런북.
- [docs/decisions.md](./docs/decisions.md): 규칙들이 나온 사고와 측정 기록.
- [CHANGELOG.md](./CHANGELOG.md): 주요 변경, 최신순.
- [AGENTS.md](./AGENTS.md): 이 저장소의 작업 규칙.

---

## 라이선스

MIT
