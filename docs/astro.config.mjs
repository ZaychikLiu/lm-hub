import { defineConfig, passthroughImageService } from 'astro/config';
import starlight from '@astrojs/starlight';

const REPO = 'https://github.com/ZaychikLiu/lm-hub';
const base = process.env.DOCS_BASE ?? '/lm-hub/docs/';
const observatory = process.env.OBSERVATORY_URL ?? 'https://zaychikliu.github.io/lm-hub/';
const observatoryLink = observatory.startsWith('http')
  ? observatory
  : `https://zaychikliu.github.io${observatory.startsWith('/') ? '' : '/'}${observatory}`;

const group = (label, zh, items, extra = {}) => ({
  label,
  translations: { 'zh-CN': zh },
  items,
  ...extra,
});

export default defineConfig({
  site: 'https://zaychikliu.github.io',
  base,
  image: { service: passthroughImageService() },
  integrations: [
    starlight({
      title: 'LM Hub',
      description:
        'Open, compute-matched architecture framework, numerical verification labs, and ML systems observatory.',
      logo: { src: './src/assets/logo.svg' },
      favicon: '/favicon.svg',
      social: { github: REPO },
      lastUpdated: false,
      customCss: ['./src/styles/custom.css'],
      defaultLocale: 'root',
      locales: {
        root: { label: 'English', lang: 'en' },
        'zh-cn': { label: '简体中文', lang: 'zh-CN' },
      },
      sidebar: [
        {
          label: 'Observatory ↗',
          translations: { 'zh-CN': '观测台 ↗' },
          link: observatoryLink,
          attrs: { target: '_self' },
        },
        group('Start Here', '开始使用', [
          'getting-started/installation',
          'getting-started/quick-start',
          'getting-started/models-api',
          'getting-started/data-and-evaluation',
          'getting-started/repository',
        ]),
        group('Protocol', '评测协议', [
          'protocol/overview',
          'protocol/versions',
          'protocol/compute',
          'protocol/parity-and-audit',
          'protocol/faq',
        ]),
        group('Methods & Plugins', '方法与插件', [
          'methods/zoo',
          'methods/sources',
          'methods/plugins',
          'methods/linear-and-ssm',
          'methods/sparse-and-kv',
          'methods/looped-and-moe',
          'methods/residual-and-memory',
          'methods/optimizers-and-precision',
        ]),
        group('Experiments & Labs', '消融与实验', [
          'experiments/ablations',
          'experiments/verification-labs',
          'experiments/vertical-tracks',
        ]),
        group('Scaling & Systems', '规模扩展与系统', [
          'scaling/overview',
          'scaling/t3-protocol',
          'scaling/mup',
          'scaling/contribute',
          'systems/roofline-and-parallelism',
        ]),
        group('Arena & Gym', '竞技场与 Gym', [
          'arena/overview',
          'arena/rules',
          'arena/disclosure',
          'arena/gym',
        ]),
        group('Results & Evidence', '结果与账本', [
          'results/leaderboard',
          'results/schemas',
          'results/evidence',
        ]),
        group('Guides', '工程指南', [
          'guides/engineering-playbook',
          'guides/distributed-and-backends',
          'guides/telemetry-and-optimizers',
          'guides/reproduce-and-export',
          'guides/submit-a-result',
          'guides/changing-shared-code',
        ]),
        group('Project', '项目', ['roadmap', 'community']),
      ],
    }),
  ],
});
