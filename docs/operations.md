# Tech Digest 운영 가이드

배포하고, 알람에 대응하고, 같은 호를 다시 보내고, 의존성을 갱신하는 절차입니다. 각 부분이 왜 그렇게
동작하는지는 [`design.md`](./design.md), 규칙이 나온 사고와 측정은 [`decisions.md`](./decisions.md)에
있습니다.

## 환경

- 계정의 앱 리전은 `ap-northeast-2`(Batch, 로그, S3, SES, SNS), Bedrock 호출은 `us-west-2`입니다.
  로그 그룹은 `/aws/batch/tech-digest-<stage>-newsletter`입니다.
- 로컬 환경은 `make install`(uv, 잠금 파일 그대로)로 만듭니다. CDK CLI는 `Makefile`의
  `CDK_VERSION`으로 고정해 `npx aws-cdk@<버전>`으로 실행합니다.
- stage 설정(`app/configs/config-<stage>.yaml`)은 gitignore 대상이고 이미지에 구워집니다. 로컬에서
  고친 설정이 그대로 배포됩니다.

### Bedrock 데이터 보존 모드

운영 계정의 us-west-2는 `aws_review`입니다. Opus 5.6과 Fable 5.x는 이 모드여야 호출됩니다. 이 모델들에
보낸 입력과 출력은 AWS가 최대 30일 보관하고, 표시된 내용은 AWS가 사람을 통해 검토할 수 있습니다.
모델 제공사에는 전달되지 않으며, 검토를 요구하지 않는 모델의 처리 방식은 바뀌지 않습니다. 설정은
계정과 리전 단위라 같은 계정의 다른 워크로드에도 적용됩니다.

```bash
aws bedrock get-account-data-retention --profile <profile> --region us-west-2
aws bedrock put-account-data-retention --mode aws_review --profile <profile> --region us-west-2
```

되돌리려면 `--mode inherit`로 설정합니다. 그러면 위 모델들은 다시 모든 호출을 거부합니다.

## 배포

1. 배포할 커밋이 `main`에 머지되고 CI를 통과했는지 봅니다. `make deploy`도 이를 확인해서, 커밋하지 않은
   변경이 있거나 CI가 통과하지 않은 커밋이면 멈춥니다.
2. 바뀌는 내용을 먼저 봅니다. 읽기 전용 변경 세트로 교체 여부까지 보여 줍니다.

   ```bash
   CONFIG_FILE_SUFFIX=prod npx aws-cdk@2.1139.0 diff NewsletterProdStack --profile <profile>
   ```

3. 배포합니다. dev 스택이 VPC와 NAT를 소유하고 prod가 그것을 쓰므로, dev의 VPC를 바꾸는 변경은
   prod를 끊습니다.

   ```bash
   make deploy STAGE=dev PROFILE=<profile>
   make deploy STAGE=prod PROFILE=<profile>
   ```

4. 기본 모델을 바꿨다면 비용 귀속용 프로파일을 만듭니다(`--all-models`는 레지스트리의 모든 모델).

   ```bash
   uv run python scripts/put_inference_profiles.py --stage prod
   ```

5. 배포한 스테이지로 시험 발송해 확인합니다. `--recipients` 실행은 보관본을 `newsletters/tests/`에
   따로 올리고 원장을 건드리지 않으므로, 이미 나간 호의 날짜를 써도 됩니다. `RUN_SUMMARY`의 `build.BUILD_COMMIT`이 배포한 커밋과 같은지 봅니다. IAM을 바꿨다면 시험 발송까지
   마쳐야 끝난 것입니다.

   ```bash
   uv run python -m app.run_batch --stage prod --end-date <날짜> --recipients you@example.com
   ```

### 되돌리기

이미지는 로컬 트리에서 만들어지므로, 이전 커밋을 체크아웃해 다시 배포하는 것이 되돌리기입니다.

1. `RUN_SUMMARY`의 `build`에서 마지막으로 정상이던 실행의 `BUILD_COMMIT`을 찾아 체크아웃합니다.
2. 그 뒤로 stage 설정을 바꿨다면 설정도 되돌립니다. 설정은 Git에 없으므로, 같은 `build`의
   `BUILD_CONFIG_SHA256`이 `shasum -a 256 app/configs/config-<stage>.yaml`의 앞 12자리와 같은지
   확인합니다.
   옛 설정 파일이 없으면 그 커밋의 이미지에서 꺼냅니다. 이미지에는 `/srv/app/configs/`에 들어 있습니다.
3. 위의 배포 3번과 5번을 그대로 합니다. `make deploy`가 없던 커밋이면 2번 명령의 `diff`를 `deploy`로 바꿔 씁니다.

나쁜 배포를 발송 시각 전에 고칠 수 없으면 스케줄을 먼저 끕니다. 이미 시작했으면 잡을 끝냅니다. 고쳐서
배포한 뒤 스케줄을 다시 켜고 [호를 보냅니다](#발송). 멈춘 잡이 이미 호를 만들었을 수 있으므로, 그 절의 표에서
"호의 내용이 잘못됨"을 따릅니다. 보관본을 지우지 않으면 **고치기 전 호**가 나갑니다.

```bash
aws events disable-rule --name tech-digest-<stage>-batch --region ap-northeast-2 --profile <profile>
aws batch terminate-job --job-id <id> --reason "bad deploy" --region ap-northeast-2 --profile <profile>
aws events enable-rule --name tech-digest-<stage>-batch --region ap-northeast-2 --profile <profile>
```

### 모델에 장애가 났을 때

`Empty Digest`나 `Model Failures`의 사유가 모델 호출 실패이고 오래갈 것 같으면, stage 설정의 모델 ID를
`app/domain/constants.py`의 `LanguageModelId` 가운데 다른 것으로 바꿔 배포합니다. `Empty Digest`였다면 호가
나가지 않았으므로 이어서 [호를 보냅니다](#발송). `Model Failures`는 이미 나간 호에서 일부 글이 빠졌다는
뜻이라 다시 보낼 것이 없습니다.

### 실행 누락 경보를 처음 만들 때

`<project>-<stage>-missing-run`은 지난 7일에 시작한 실행이 없으면 울리고, 데이터가 없으면 위반으로
봅니다. 메트릭 필터는 만들어진 뒤의 로그만 세므로, 경보를 처음 배포하면 다음 정기 실행까지 경보
상태가 됩니다. 그 주에 이미 실행이 끝났다면 배포 직후 데이터 하나를 넣어 둡니다.

```bash
aws cloudwatch put-metric-data --region ap-northeast-2 --profile <profile> \
  --namespace tech-digest-<stage> --metric-name RunsStarted --value 1
```

## 알람과 대응

앱 알림(`Crawl Health`, `Empty Digest`, `Model Failures`, `Newsletter Clipped`, `No Recipients`,
`Newsletter Archive`, `Newsletter Delivery`)의 발동 조건은 [design.md의 SNS 알림](./design.md#sns-알림)이 정본입니다. 모두
같은 SNS 토픽으로 오고, 정상 실행에서는 아무 알림도 오지 않습니다.

| 경보 | 뜻 | 확인할 것 |
| --- | --- | --- |
| Batch `FAILED` 이벤트 | 잡이 실패했거나 RUNNABLE 한도를 넘겨 취소됨 | 로그 그룹의 마지막 스트림, 잡의 `statusReason`. 종료 코드 1은 앱이 이미 실패 알림을 보낸 실패라 재시도하지 않습니다 |
| `...-batch-job-failed-undelivered` | FAILED 알림을 SNS로 배달하지 못함 | 토픽 정책(EventBridge 허용 문)과 토픽 존재 여부, 그리고 Batch 콘솔에서 실패한 잡 |
| `...-schedule-dlq` | 예약 호출이 대상에 배달되지 못해 데드레터 큐로 감(새 메시지마다 울림) | 큐의 메시지 본문(오류 사유), 잡 큐·정의가 살아 있는지. 그 주 호는 [수동으로 보내고](#발송), 원인을 본 메시지는 큐에서 지웁니다 |
| `...-missing-run` | 지난 7일에 시작한 실행이 없음 | 스케줄 규칙이 켜져 있는지, 잡이 제출됐는지, RUNNABLE에 머물러 있는지. 실행일에 울렸다가 한 시간 안에 풀리면 시작이 지난주보다 늦어진 것입니다. 스케줄을 옮긴 뒤에는 위의 첫 배포 때처럼 데이터 하나를 넣습니다 |
| 예산 메일(`tech-digest-<stage>-monthly`) | `Project` 태그 비용이 월 예산의 80%를 넘었거나 예측이 100%를 넘음 | Cost Explorer에서 `Project` 태그로 서비스별 비용 |
| 비용 이상 메일 | 하루 예산치 이상의 이상 비용 | 같은 방법으로 원인 서비스와 사용 유형 |

### 소스와 내용

- "No posts found"가 뜰 때: 크롤 헬스 알림이나 로그에서 `FAILED` 소스를 확인하세요. 날짜
  윈도우(`days_back`)가 최신 글을 포함하는지도 확인합니다.
- 특정 소스가 안 보일 때: 헬스 리포트에서 `FAILED`(페치 오류/안티봇)인지 `EMPTY`인지 찾고,
  `EMPTY`면 **후보 개수**를 보세요([design.md의 크롤 헬스](./design.md#크롤-헬스)). `offered 14
  item(s)`이면 그 블로그가 이번 주에 글을 안 쓴 것이니 할 일이 없습니다. `offered 0 items — LIKELY
  BROKEN`이면 피드가 이전했거나 스크레이퍼 셀렉터가 깨진 것입니다. RSS 소스는 설정 URL을 갱신하고,
  스크레이퍼 소스는 `ITEM_SELECTOR`와 `_parse_item`의 셀렉터를 실제 페이지와 맞추세요.
- **"Sources offering nothing" 알림이 왔을 때:** 위와 같습니다. 알림 본문의 "Check these"에 확인할
  URL이 들어 있습니다. 스크레이퍼 소스라면 해당 사이트를 브라우저로 열어 마크업이 바뀌었는지 보고,
  `tests/fixtures/scrapers/`의 fixture를 새 마크업으로 갱신한 뒤 스크레이퍼를 맞추는 것이 이
  프로젝트의 순서입니다. 사이트가 RSS를 내놓았다면 스크레이퍼를 지우고 피드로 옮기는 편이 낫습니다.
- 요약이 비거나 너무 짧을 때: 콘텐츠 게이트가 이를 막아 주지만, 충실한 글까지 제외된다면 임계값을
  내리기 전에 본문 추출부터 확인하세요. 그다음에 `scraping.min_content_length`를 조정합니다.

### 발송

다시 보내는 명령은 하나입니다. 원래 발행일을 주고, 수신자는 적지 않습니다. 먼저 Batch 콘솔에서 같은
스테이지의 잡이 대기하거나 돌고 있지 않은지 봅니다.

```bash
uv run python -m app.run_batch --stage prod --end-date <발행일>
```

이 명령은 S3에 그 호의 보관본이 있으면 **그대로** 이어 보내고, 원장에 적힌 사람은 건너뜁니다. 그래서 먼저
무엇을 지울지가 상황마다 다릅니다.

S3 쓰기 실패 알림이 있었던 호는 예외입니다. `Ledger: could not be written`이면 이 명령을 쓰지 않습니다. 이미 받은
사람까지 다시 받으므로, 알림에 적힌 실패한 주소에만 `--recipients`로 보냅니다. `Newsletter Archive`였다면 이어
보낼 보관본이 없어서, 못 받은 사람은 새로 만든 호를 받습니다.

| 상황 | 먼저 지울 것 | 결과 |
| --- | --- | --- |
| 호가 나가지 않았거나 일부만 받았고, 내용은 맞음 | 없음 | 못 받은 사람만 같은 호를 받습니다 |
| 호의 내용이 잘못됨 | 보관본 | 못 받은 사람만 새로 만든 호를 받습니다 |
| 내용이 잘못됐고, 이미 받은 사람에게도 고친 호를 보냄 | 보관본과 원장 | 전원이 새로 만든 호를 받습니다 |
| 내용은 맞고, 전원에게 한 번 더 보냄 | 원장 | 전원이 같은 호를 받습니다 |

런타임 역할에는 삭제 권한이 없으므로 운영자 자격 증명으로 지웁니다.

```bash
# 보관본
aws s3 rm s3://<bucket>/<prefix>/newsletters/newsletter-<stage>-<date>-ko.html --profile <profile>
# 원장
aws s3 rm s3://<bucket>/<prefix>/deliveries/delivered-<stage>-<date>-ko.json --profile <profile>
```

특정 주소로만 보내려면 `--recipients you@example.com`을 씁니다. 호를 새로 만들어 그 주소로만 보내고, 보관본과
원장은 건드리지 않습니다.

- **"another run"이나 `ObjectChanged`로 실패했을 때:** 두 실행이 같은 호를 보내다가 하나가 멈춘 것입니다.
  남은 실행이 끝났는지 보고, 끝났는데도 못 받은 사람이 있으면 위 명령을 한 번 더 돌립니다.
- **같은 호를 두 번 받았을 때:** 전달 원장이 동작하지 않은 것입니다. 로그에서
  `Could not update the delivery ledger`를 찾아 S3 쓰기 실패를 확인하고, 원장 객체가 존재하는지
  보세요. 원장은 **fail open**이라 못 읽으면 전원에게 보냅니다.
- **이메일이 안 갈 때:** SES 아이덴티티·검증 상태와 발신자 주소를 확인하세요. 실패 알림에서
  구체적인 오류를 볼 수 있습니다.

## 의존성 갱신

1. `pyproject.toml`의 범위를 고칩니다. 범위를 선언하는 곳은 여기 하나뿐입니다.
2. `make lock`으로 `uv.lock`과 이미지용 내보내기(`app/requirements.lock`)를 함께 갱신합니다.
3. `make check`를 돌리고, 이미지가 바뀌었으면 PR의 Docker 잡이 빌드와 임포트 검사를 통과하는지
   봅니다.
4. 의존성 감사가 고친 릴리스 없는 권고로 실패하면 `audit.yml`에 그 id를 이유와 함께 제외하고, 고친
   버전이 나오면 제외를 지웁니다.

## 저장소 규칙

- `main`은 브랜치 보호가 걸려 있습니다. PR이 필요하고, 필수 검사는 "Lint, type-check & test",
  "CDK synth (validate infra)", "Docker build & import check", "Secret scan"이며(엄격 모드),
  관리자에게도 적용됩니다. 의존성 감사는 PR과 무관한 새 권고로도 실패하므로 별도 워크플로에 두고 필수에서 뺐습니다. PR은
  리베이스 머지합니다.
- 시험 발송은 자기 주소로만 합니다(`--recipients`). 목록 발송은 정기 실행과, 놓친 호를 복구할 때만
  합니다.
