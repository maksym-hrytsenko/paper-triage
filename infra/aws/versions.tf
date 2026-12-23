terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
  # Local state by default. For a team: an S3 backend with locking (see README.md).
}

provider "aws" {
  region = var.region
  default_tags {
    tags = {
      project    = "paper-triage"
      managed_by = "terraform"
    }
  }
}
