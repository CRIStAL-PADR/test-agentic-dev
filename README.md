# test-agentic-dev

Workflow Mistral Studio : digest d'activité d'un dépôt GitHub publié sur Slack.

Étant donné un dépôt GitHub (`owner/nom`) et une date, le workflow liste les PRs fusionnées
depuis cette date et les PRs encore en attente de revue, génère un résumé en une ligne par PR
via un modèle Mistral, et publie le digest dans la conversation Slack de l'utilisateur avec
lui-même.

- Code du workflow : branche `vibe/` via pull request vers `main`.
- Déploiement : déploiement managé Mistral Cloud (région `nl-north-1`).
