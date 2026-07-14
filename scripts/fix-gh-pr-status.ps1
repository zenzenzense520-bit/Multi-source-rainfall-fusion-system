#!/usr/bin/env pwsh
# 修复 gh CLI token 权限并演示正确的 PR 状态获取方式
# 生成日期: 2026-07-14

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "GitHub CLI PR 状态获取修复指南" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# 1. 检查当前 token 权限
Write-Host "【步骤1】检查当前 token 权限..." -ForegroundColor Yellow
$env:GH_TOKEN = [System.Environment]::GetEnvironmentVariable("GH_TOKEN", "User")
if (-not $env:GH_TOKEN) {
    $env:GH_TOKEN = [System.Environment]::GetEnvironmentVariable("GH_TOKEN", "Machine")
}

if ($env:GH_TOKEN) {
    $headers = @{ Authorization = "token $env:GH_TOKEN"; Accept = "application/vnd.github.v3+json" }
    try {
        $resp = Invoke-WebRequest -Uri "https://api.github.com/user" -Headers $headers -Method HEAD -UseBasicParsing
        $scopes = $resp.Headers['X-OAuth-Scopes']
        Write-Host "当前 Token Scopes: $scopes" -ForegroundColor Green
        if ($scopes -notmatch "read:org") {
            Write-Host "⚠️  缺少 read:org 权限！需要重新生成 Token。" -ForegroundColor Red
        }
    } catch {
        Write-Host "Token 验证失败: $_" -ForegroundColor Red
    }
} else {
    Write-Host "未找到 GH_TOKEN 环境变量" -ForegroundColor Red
}

Write-Host ""
Write-Host "【步骤2】重新生成 Token（带 read:org 权限）" -ForegroundColor Yellow
Write-Host "请访问: https://github.com/settings/tokens/new"
Write-Host "勾选以下权限:"
Write-Host "  ☑ repo (完整仓库权限)"
Write-Host "  ☑ read:org (读取组织信息)"
Write-Host "  ☑ read:user (读取用户信息，可选)"
Write-Host ""
Write-Host "生成后，在 PowerShell 中执行:"
Write-Host '[System.Environment]::SetEnvironmentVariable("GH_TOKEN", "ghp_你的新token", "User")' -ForegroundColor Cyan
Write-Host ""

# 2. 演示正确的 PR 状态获取方式
Write-Host "【步骤3】正确的 PR 状态获取命令" -ForegroundColor Yellow
Write-Host ""
Write-Host "# 获取仓库中所有 open PR 的列表（支持 JSON 输出）:" -ForegroundColor Gray
Write-Host 'gh pr list --repo owner/repo --state open --json number,title,state,author,createdAt,mergeStateStatus,reviewDecision' -ForegroundColor Cyan
Write-Host ""
Write-Host "# 查看单个 PR 的详细信息:" -ForegroundColor Gray
Write-Host 'gh pr view 123 --repo owner/repo --json number,title,state,mergeStateStatus,reviewDecision,latestReviews,commits' -ForegroundColor Cyan
Write-Host ""
Write-Host "# 获取 PR 的 checks 状态:" -ForegroundColor Gray
Write-Host 'gh pr checks 123 --repo owner/repo' -ForegroundColor Cyan
Write-Host ""
Write-Host "# 查看与你相关的 PR 概览（文本格式，不支持 JSON）:" -ForegroundColor Gray
Write-Host 'gh pr status --repo owner/repo' -ForegroundColor Cyan
Write-Host ""

# 3. 实际演示
Write-Host "【步骤4】实际演示" -ForegroundColor Yellow
Write-Host "尝试获取 microsoft/vscode 的最近 PR..." -ForegroundColor Gray
gh pr list --repo microsoft/vscode --limit 3 --json number,title,state,author,mergeStateStatus,reviewDecision 2>$null | ConvertFrom-Json | ForEach-Object {
    Write-Host "  PR #$($_.number): $($_.title)" -ForegroundColor White
    Write-Host "    状态: $($_.state) | 合并状态: $($_.mergeStateStatus) | 审查: $($_.reviewDecision)" -ForegroundColor Gray
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "修复完成！请按照步骤2更新你的 Token。" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
