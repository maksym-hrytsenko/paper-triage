output "artifacts_bucket" { value = aws_s3_bucket.artifacts.bucket }
output "ecr_repository_url" { value = aws_ecr_repository.api.repository_url }
output "ci_role_arn" { value = aws_iam_role.ci.arn }
output "api_url" {
  value = var.enable_app_runner ? "https://${aws_apprunner_service.api[0].service_url}" : null
}
