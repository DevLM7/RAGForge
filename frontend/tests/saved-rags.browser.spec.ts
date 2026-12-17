import { expect, test, type Page } from '@playwright/test'

async function createRag(page: Page, name: string) {
  await page.getByLabel('RAG name').fill(name)
  await page.getByRole('button', {name: 'Create RAG'}).click()
  await expect(page.getByRole('heading', {name: 'Upload documents'})).toBeVisible()
  await expect(page.getByText('No documents indexed.')).toBeVisible()
}

async function ask(page: Page, question: string, citation: string) {
  await page.getByLabel('Question', {exact: true}).fill(question)
  await page.getByRole('button', {name: 'Send question'}).click()
  await expect(page.getByRole('status')).toHaveText('Chat saved.')
  await expect(page.getByRole('region', {name: 'Conversation'}).getByText(citation, {exact: true})).toBeVisible()
}

test('all lessons and downloads open without starting the Python runtime', async ({page}) => {
  const runtimeRequests: string[] = []
  page.on('request', request => {
    if (new URL(request.url()).pathname.includes('/runtime/')) runtimeRequests.push(request.url())
  })
  await page.goto('./')
  await page.getByRole('link', {name: 'Learning modules'}).click()
  const curriculum = page.locator('.lesson-list')
  await expect(curriculum.getByRole('button')).toHaveCount(18)
  await curriculum.getByRole('button', {name: '01 · Introduction to RAG'}).click()
  await expect(page.getByRole('heading', {name: '01 · Introduction to RAG', exact: true})).toBeVisible()
  await page.getByRole('button', {name: 'Solutions'}).click()
  await expect(page.getByRole('heading', {name: '01 · Introduction to RAG exercise solution'})).toBeVisible()
  for (const [label, filename] of [['Python', 'example.py'], ['Notebook', 'lesson.ipynb']]) {
    const download = page.waitForEvent('download')
    await page.getByRole('button', {name: label, exact: true}).click()
    expect((await download).suggestedFilename()).toBe(filename)
  }
  await curriculum.getByRole('button', {name: '18 · Deployment, caching and monitoring'}).click()
  await expect(page.getByRole('heading', {name: '18 · Deployment, caching and monitoring'})).toBeVisible()
  expect(runtimeRequests).toEqual([])
})

test('an updated build preserves the unsent question and rejects a revenue-only count', async ({page}) => {
  test.setTimeout(150000)
  await page.goto('./')
  await createRag(page, 'Product report')
  await page.getByLabel('Files', {exact: true}).setInputFiles({
    name: 'report.txt', mimeType: 'text/plain',
    buffer: Buffer.from('iPhone revenue was $254,098 million in 2026.\nThere were no changes to internal controls during 2026.'),
  })
  await page.getByRole('button', {name: 'Upload and index'}).click()
  await expect(page.getByText('report.txt', {exact: true})).toBeVisible()
  await page.getByRole('link', {name: 'Open chat'}).click()
  await ask(page, 'What was iPhone revenue?', '[S1] report.txt')
  await expect(page.locator('p.answer')).toContainText('254,098')
  await expect(page.getByText(/Local QA model ·/)).toBeVisible()

  const release = 'b'.repeat(40)
  await page.route(/\/version\.txt\?check=\d+$/, route => route.fulfill({body: release}), {times: 1})
  const question = page.getByRole('textbox', {name: 'Question', exact: true})
  const unitCount = 'How many iPhones were sold in 2026?'
  await question.fill(unitCount)
  const reloaded = page.waitForEvent('domcontentloaded')
  await page.getByRole('button', {name: 'Send question'}).click()
  await reloaded
  await expect(page).toHaveURL(new RegExp(`[?&]build=${release}#query$`))
  await expect(question).toHaveValue(unitCount, {timeout: 65000})
  await expect(page.locator('p.answer')).toHaveCount(1)

  await page.getByRole('button', {name: 'Send question'}).click()
  await expect(page.getByRole('status')).toHaveText('Chat saved.')
  await expect(page.locator('p.answer')).toHaveCount(2)
  await expect(page.locator('p.answer').last()).toHaveText("I don't have enough evidence in the indexed documents to answer.")
  await expect(page.locator('.chat-turn').last().getByText('[S1] report.txt', {exact: true})).toHaveCount(0)
})

test('personal RAGs and their chats survive reload without sharing documents', async ({page, browser}) => {
  await page.goto('./')
  await createRag(page, 'Orchard notes')
  await expect(page.getByText(/200 pages per PDF/)).toBeVisible()
  await page.getByLabel('Files', {exact: true}).setInputFiles({
    name: 'orchard.txt', mimeType: 'text/plain',
    buffer: Buffer.from('The orchard harvested 742 peaches in September. Café staff counted the boxes.'),
  })
  await page.getByRole('button', {name: 'Upload and index'}).click()
  await expect(page.getByText('orchard.txt', {exact: true})).toBeVisible()
  await page.getByRole('link', {name: 'Edit upload limits'}).click()
  await page.getByLabel('PDF page limit').fill('150')
  await page.getByLabel('Retrieval method').selectOption('bm25')
  await page.getByRole('button', {name: 'Apply configuration'}).click()
  await expect(page.getByRole('status')).toHaveText('Pipeline configuration applied.')
  await page.getByRole('link', {name: 'Chat', exact: true}).click()

  const firstQuestion = 'How many peaches did the orchard harvest?'
  await ask(page, firstQuestion, '[S1] orchard.txt')
  await expect(page.locator('p.answer')).toContainText('742')
  await page.getByRole('button', {name: 'New chat', exact: true}).click()
  await ask(page, 'Who counted the boxes?', '[S1] orchard.txt')
  await expect(page.locator('p.answer')).toContainText('Café staff')

  await page.getByRole('link', {name: 'My RAGs', exact: true}).click()
  await createRag(page, 'Ferry notes')
  await page.getByLabel('Files', {exact: true}).setInputFiles({
    name: 'ferry.txt', mimeType: 'text/plain', buffer: Buffer.from('The Maple ferry boards at North Pier.'),
  })
  await page.getByRole('button', {name: 'Upload and index'}).click()
  await expect(page.getByText('ferry.txt', {exact: true})).toBeVisible()
  await expect(page.getByText('orchard.txt', {exact: true})).toHaveCount(0)
  await page.getByRole('link', {name: 'Chat', exact: true}).click()
  await ask(page, 'Where does the Maple ferry board?', '[S1] ferry.txt')
  await expect(page.locator('p.answer')).toContainText('North Pier')
  await expect(page.getByRole('button', {name: firstQuestion, exact: true})).toHaveCount(0)

  await page.reload()
  await expect(page.getByText('[S1] ferry.txt', {exact: true})).toBeVisible()
  await page.getByRole('link', {name: 'My RAGs', exact: true}).click()
  await page.getByRole('button', {name: 'Orchard notes', exact: true}).click()
  await page.getByRole('button', {name: firstQuestion, exact: true}).click()
  await expect(page.locator('p.answer')).toContainText('742')
  await expect(page.getByText('[S1] ferry.txt', {exact: true})).toHaveCount(0)
  await expect(page.getByRole('button', {name: 'Who counted the boxes?', exact: true})).toBeVisible()
  await page.getByLabel('Question', {exact: true}).fill('When were the peaches harvested?')
  await page.getByRole('button', {name: 'Send question'}).click()
  await expect(page.getByRole('status')).toHaveText('Chat saved.')
  await expect(page.getByRole('heading', {name: 'Answer', exact: true})).toHaveCount(2)
  await page.getByRole('link', {name: 'Pipeline builder'}).click()
  await expect(page.getByLabel('Retrieval method')).toHaveValue('bm25')
  await expect(page.getByLabel('PDF page limit')).toHaveValue('150')

  await page.getByRole('link', {name: 'My RAGs', exact: true}).click()
  await createRag(page, 'Financial tables')
  await page.getByLabel('Files', {exact: true}).setInputFiles({
    name: 'annual.txt', mimeType: 'text/plain',
    buffer: Buffer.from('Morrow Labs\n(In millions)\n2026 2025\nNet income $ 7,420 $ 6,214\n\nCash paid for income taxes, net in 2026 was $ 49.'),
  })
  await page.getByRole('button', {name: 'Upload and index'}).click()
  await expect(page.getByText('annual.txt', {exact: true})).toBeVisible()
  await page.getByRole('link', {name: 'Open chat'}).click()
  await ask(page, "What was Morrow's net income in 2026?", '[S1] annual.txt')
  await expect(page.locator('p.answer')).toHaveText('Net income in 2026 was $7,420 million. [S1]')

  const visitor = await browser.newPage()
  try {
    await visitor.goto('./')
    await expect(visitor.getByText('Your saved RAGs will appear here.')).toBeVisible()
    await visitor.getByRole('link', {name: 'Atlas demo', exact: true}).click()
    await expect(visitor).toHaveURL(/#atlas$/)
    await expect(visitor.getByRole('heading', {name: 'Atlas demo', exact: true})).toBeVisible()
    await expect(visitor.getByText('atlas/microgrid.md', {exact: true})).toBeVisible()
    await visitor.getByRole('link', {name: 'Open playground'}).click()
    await visitor.getByRole('button', {name: 'Use sample question'}).click()
    await visitor.getByRole('button', {name: 'Run query'}).click()
    await expect(visitor.getByText('[S1] atlas/microgrid.md', {exact: true})).toBeVisible()
  } finally {
    await visitor.close()
  }
})
