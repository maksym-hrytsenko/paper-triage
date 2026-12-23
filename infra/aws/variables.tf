variable "region" {
  description = "AWS region (Frankfurt is the closest to Prague)."
  type        = string
  default     = "eu-central-1"
}

variable "name" {
  description = "Prefix for resource names."
  type        = string
  default     = "paper-triage"
}

variable "budget_limit_usd" {
  description = "Monthly cost budget; alerts at 50%, 80% and 100% (forecast)."
  type        = number
  default     = 5
}

variable "budget_email" {
  description = "Where budget alerts go. Required: there is no default on purpose."
  type        = string
}

variable "github_repository" {
  description = "owner/repo allowed to assume the CI role through GitHub OIDC."
  type        = string
}

variable "create_github_oidc_provider" {
  description = "Set false if the account already has the GitHub OIDC provider."
  type        = bool
  default     = true
}

variable "enable_app_runner" {
  description = "Run the API on App Runner. Costs money while it exists (~USD 5+/month idle)."
  type        = bool
  default     = false
}
