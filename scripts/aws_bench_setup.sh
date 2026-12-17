#!/usr/bin/env bash
# One-time bootstrap for .github/workflows/gpu-bench.yml (GitHub Actions -> AWS OIDC).
#
# Creates:
#   1. GitHub OIDC identity provider (if not already present in the AWS account)
#   2. Scoped IAM role `kvrouter-gpu-bench-gha` (trusted ONLY by this repo's master branch)
#   3. EC2 IAM role + instance profile `kvrouter-gpu-bench-ec2` (SSM + optional S3 upload)
#   4. Sets GitHub repo variables AWS_BENCH_ROLE_ARN and AWS_REGION (via `gh variable set`)
#
# Usage:
#   AWS_REGION=us-west-2 GITHUB_REPO=dasuzuki1/kvrouter ./scripts/aws_bench_setup.sh
#   # Optional S3 bucket for PNG + JSON artifacts:
#   AWS_BENCH_S3_BUCKET=my-bench-bucket ./scripts/aws_bench_setup.sh
set -euo pipefail

AWS_REGION="${AWS_REGION:-us-west-2}"
GITHUB_REPO="${GITHUB_REPO:-dasuzuki1/kvrouter}"
S3_BUCKET="${AWS_BENCH_S3_BUCKET:-}"
GHA_ROLE_NAME="kvrouter-gpu-bench-gha"
EC2_ROLE_NAME="kvrouter-gpu-bench-ec2"

ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
echo "AWS Account: ${ACCOUNT_ID} | Region: ${AWS_REGION} | Repo: ${GITHUB_REPO}"

echo "==> Checking EC2 G/VT GPU vCPU quotas in ${AWS_REGION}..."
aws service-quotas get-service-quota \
  --region "${AWS_REGION}" \
  --service-code ec2 \
  --quota-code L-DB2E81BA \
  --query "Quota.{Name:QuotaName,Value:Value}" --output table || true
aws service-quotas get-service-quota \
  --region "${AWS_REGION}" \
  --service-code ec2 \
  --quota-code L-3819A6DF \
  --query "Quota.{Name:QuotaName,Value:Value}" --output table || true

echo "==> Ensuring GitHub OIDC provider exists..."
OIDC_ARN="arn:aws:iam::${ACCOUNT_ID}:oidc-provider/token.actions.githubusercontent.com"
if ! aws iam get-open-id-connect-provider --open-id-connect-provider-arn "${OIDC_ARN}" >/dev/null 2>&1; then
  aws iam create-open-id-connect-provider \
    --url "https://token.actions.githubusercontent.com" \
    --client-id-list "sts.amazonaws.com" \
    --thumbprint-list "6938fd4d98bab03faadb97b34396831e3780aea1" "1c58a3a8518e8759bf075b76b750d4f2df264fcd" >/dev/null
  echo "Created OIDC provider: ${OIDC_ARN}"
else
  echo "OIDC provider already exists."
fi

echo "==> Creating/updating EC2 instance profile (${EC2_ROLE_NAME})..."
cat > /tmp/ec2_trust.json <<'EOF'
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": {"Service": "ec2.amazonaws.com"},
    "Action": "sts:AssumeRole"
  }]
}
EOF
aws iam create-role --role-name "${EC2_ROLE_NAME}" --assume-role-policy-document file:///tmp/ec2_trust.json >/dev/null 2>&1 || true
aws iam attach-role-policy --role-name "${EC2_ROLE_NAME}" --policy-arn "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
aws iam create-instance-profile --instance-profile-name "${EC2_ROLE_NAME}" >/dev/null 2>&1 || true
aws iam add-role-to-instance-profile --instance-profile-name "${EC2_ROLE_NAME}" --role-name "${EC2_ROLE_NAME}" 2>/dev/null || true

if [ -n "${S3_BUCKET}" ]; then
  cat > /tmp/ec2_s3_policy.json <<EOF
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Action": ["s3:PutObject", "s3:GetObject", "s3:ListBucket"],
    "Resource": ["arn:aws:s3:::${S3_BUCKET}", "arn:aws:s3:::${S3_BUCKET}/kvrouter-bench/*"]
  }]
}
EOF
  aws iam put-role-policy --role-name "${EC2_ROLE_NAME}" --policy-name "kvrouter-bench-s3" --policy-document file:///tmp/ec2_s3_policy.json
fi

echo "==> Creating/updating GitHub Actions OIDC role (${GHA_ROLE_NAME})..."
cat > /tmp/gha_trust.json <<EOF
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": {"Federated": "${OIDC_ARN}"},
    "Action": "sts:AssumeRoleWithWebIdentity",
    "Condition": {
      "StringEquals": {
        "token.actions.githubusercontent.com:aud": "sts.amazonaws.com",
        "token.actions.githubusercontent.com:sub": "repo:${GITHUB_REPO}:ref:refs/heads/master"
      }
    }
  }]
}
EOF
aws iam create-role --role-name "${GHA_ROLE_NAME}" --assume-role-policy-document file:///tmp/gha_trust.json >/dev/null 2>&1 || \
  aws iam update-assume-role-policy --role-name "${GHA_ROLE_NAME}" --policy-document file:///tmp/gha_trust.json

S3_STMT=""
if [ -n "${S3_BUCKET}" ]; then
  S3_STMT=",{\"Effect\":\"Allow\",\"Action\":[\"s3:GetObject\",\"s3:ListBucket\"],\"Resource\":[\"arn:aws:s3:::${S3_BUCKET}\",\"arn:aws:s3:::${S3_BUCKET}/kvrouter-bench/*\"]}"
fi

cat > /tmp/gha_policy.json <<EOF
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "ec2:RunInstances",
        "ec2:CreateTags",
        "ec2:DescribeInstances",
        "ec2:TerminateInstances",
        "ssm:GetParameter",
        "ssm:DescribeInstanceInformation",
        "ssm:SendCommand",
        "ssm:GetCommandInvocation"
      ],
      "Resource": "*"
    },
    {
      "Effect": "Allow",
      "Action": "iam:PassRole",
      "Resource": "arn:aws:iam::${ACCOUNT_ID}:role/${EC2_ROLE_NAME}"
    }${S3_STMT}
  ]
}
EOF
aws iam put-role-policy --role-name "${GHA_ROLE_NAME}" --policy-name "kvrouter-gpu-bench" --policy-document file:///tmp/gha_policy.json

GHA_ROLE_ARN="arn:aws:iam::${ACCOUNT_ID}:role/${GHA_ROLE_NAME}"
rm -f /tmp/ec2_trust.json /tmp/ec2_s3_policy.json /tmp/gha_trust.json /tmp/gha_policy.json

echo ""
echo "Setup complete!"
echo "  AWS_BENCH_ROLE_ARN=${GHA_ROLE_ARN}"
echo "  AWS_REGION=${AWS_REGION}"

if command -v gh >/dev/null 2>&1; then
  gh variable set AWS_BENCH_ROLE_ARN --repo "${GITHUB_REPO}" --body "${GHA_ROLE_ARN}"
  gh variable set AWS_REGION --repo "${GITHUB_REPO}" --body "${AWS_REGION}"
  if [ -n "${S3_BUCKET}" ]; then
    gh variable set AWS_BENCH_S3_BUCKET --repo "${GITHUB_REPO}" --body "${S3_BUCKET}"
  fi
  echo "Configured GitHub repository variables on ${GITHUB_REPO}."
else
  echo "Set these repository variables in GitHub -> Settings -> Secrets and variables -> Actions -> Variables."
fi
