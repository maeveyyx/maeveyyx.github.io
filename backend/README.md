# Leave a Little Light — Cloudflare Workers + D1 部署说明

只保存匿名星星坐标、半径、颜色和时间戳，不收集姓名、邮箱或 IP。

## 1. 创建 D1 数据库并建表
```bash
npx wrangler d1 create maeve_stars
# 将返回的 database_id 填入 backend/wrangler.toml
npx wrangler d1 execute maeve_stars --remote --file=./schema.sql
```

## 2. 部署 Worker
```bash
cd backend
npx wrangler deploy
```

## 3. 绑定到前端
在 `index.html` 中加载 `light/light.js` 之前设置：
```html
<script>window.LIGHT_API_ENDPOINT = "https://maeve-little-light.<your-subdomain>.workers.dev";</script>
```
未配置该变量时，页面会自动诚实地运行在「本地预览星空」模式，不会伪造任何全球访客数据。
