import { Runner } from '@openai/agents-core';
import { ScriptedModel, assistantMessage } from '@openai/agents-core/testing';
import {
  Manifest,
  SandboxAgent,
  SandboxConfigurationError,
  SandboxProviderError,
  SandboxUnsupportedFeatureError,
  SandboxWorkspaceReadNotFoundError,
} from '@openai/agents-core/sandbox';
import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest';
import { AmberSandboxClient } from '../../src/sandbox/amber';
import {
  resolvedRemoteEffectivePathFromCommand,
  resolvedRemotePathFromValidationCommand,
} from './remotePathValidation';
import { makeTarArchive } from './tarFixture';

// The SDK cannot be installed in this workspace yet, so this in-memory double
// stands in for the `@amber-sandbox/sdk` module boundary.
const sdk = vi.hoisted(() => {
  class AmberError extends Error {}
  class AmberApiError extends AmberError {
    readonly retryable = false;
    constructor(
      readonly status: number,
      readonly code: string,
      readonly apiMessage: string,
      readonly data: Record<string, unknown> | null = null,
    ) {
      super(`[${status} ${code}] ${apiMessage}`);
    }
  }
  // The SDK maps HTTP 404 and 410 to AmberNotFoundError. Use 410 here so the
  // tests rely on the error class, not on the shared 404 heuristic.
  class AmberNotFoundError extends AmberApiError {
    constructor() {
      super(410, 'gone', 'the box is gone');
    }
  }
  return {
    AmberError,
    AmberApiError,
    AmberNotFoundError,
    clientOptions: [] as unknown[],
    create: vi.fn(),
    get: vi.fn(),
    close: vi.fn(),
    exec: vi.fn(),
    uploadBytes: vi.fn(),
    downloadBytes: vi.fn(),
    deleteBox: vi.fn(),
  };
});

vi.mock('@amber-sandbox/sdk', () => ({
  AmberError: sdk.AmberError,
  AmberApiError: sdk.AmberApiError,
  AmberNotFoundError: sdk.AmberNotFoundError,
  AmberClient: class {
    constructor(options: unknown) {
      sdk.clientOptions.push(options);
    }
    create = sdk.create;
    get = sdk.get;
    close = sdk.close;
  },
}));

const TEST_KEY = 'test-amber-key';
const ROOT = '/home/agent/workspace';
const files = new Map<string, Uint8Array>();

function box(id: string, state = 'running') {
  return {
    id,
    info: { state },
    exec: sdk.exec,
    uploadBytes: sdk.uploadBytes,
    downloadBytes: sdk.downloadBytes,
    delete: sdk.deleteBox,
  };
}

function execResult(returncode: number, stdout = '', stderr = '') {
  return { returncode, stdoutText: stdout, stderrText: stderr };
}

describe('AmberSandboxClient', () => {
  beforeEach(() => {
    vi.stubEnv('AMBER_API_KEY', undefined);
    files.clear();
    sdk.clientOptions.length = 0;
    for (const mock of [
      sdk.create,
      sdk.get,
      sdk.close,
      sdk.exec,
      sdk.uploadBytes,
      sdk.downloadBytes,
      sdk.deleteBox,
    ]) {
      mock.mockReset();
    }
    sdk.create.mockResolvedValue(box('box_created'));
    sdk.get.mockImplementation(async (boxId: string) => box(boxId));
    sdk.deleteBox.mockResolvedValue({ state: 'deleted' });
    sdk.uploadBytes.mockImplementation(
      async (path: string, data: Uint8Array | string) => {
        files.set(
          path,
          typeof data === 'string' ? new TextEncoder().encode(data) : data,
        );
      },
    );
    sdk.downloadBytes.mockImplementation(async (path: string) => {
      const data = files.get(path);
      if (!data) {
        throw new Error(`missing ${path}`);
      }
      return data;
    });
    sdk.exec.mockImplementation(async (command: string) => {
      const resolvedPath =
        resolvedRemotePathFromValidationCommand(command) ??
        resolvedRemoteEffectivePathFromCommand(command);
      if (resolvedPath) {
        return execResult(0, `${resolvedPath}\n`);
      }
      const archivePath = command.match(/ -cf '([^']+)'/u)?.[1];
      if (archivePath) {
        files.set(
          archivePath,
          makeTarArchive([{ name: 'README.md', content: '# Hello\n' }]),
        );
      }
      return execResult(0);
    });
  });

  afterEach(() => {
    vi.unstubAllEnvs();
  });

  test('creates a box with SDK defaults, writes the manifest, and runs commands', async () => {
    const client = new AmberSandboxClient({ apiKey: TEST_KEY });
    const session = await client.create(
      new Manifest({
        entries: { 'README.md': { type: 'file', content: '# Hello\n' } },
      }),
    );
    sdk.exec.mockResolvedValueOnce(execResult(2, 'partial\n', 'boom\n'));

    const output = await session.execCommand({ cmd: 'make test' });

    expect(sdk.clientOptions).toEqual([{ apiKey: TEST_KEY }]);
    expect(sdk.create).toHaveBeenCalledOnce();
    expect(Object.keys(sdk.create.mock.calls[0][0])).toEqual([]);
    expect(session.state.boxId).toBe('box_created');
    expect(session.state.manifest.root).toBe(ROOT);
    expect(sdk.exec).toHaveBeenCalledWith(`mkdir -p -- '${ROOT}'`, {
      cwd: '/',
      env: {},
    });
    expect(new TextDecoder().decode(files.get(`${ROOT}/README.md`))).toBe(
      '# Hello\n',
    );
    expect(sdk.exec).toHaveBeenLastCalledWith('make test', {
      cwd: ROOT,
      env: {},
    });
    expect(output).toContain('Process exited with code 2');
    expect(output).toContain('partial');
    expect(output).toContain('boom');
  });

  test('applies commandTimeoutMs only to commands the agent runs', async () => {
    const session = await new AmberSandboxClient({
      apiKey: TEST_KEY,
      commandTimeoutMs: 30_000,
    }).create();

    await session.execCommand({ cmd: 'sleep 60' });

    expect(sdk.exec).toHaveBeenCalledWith(`mkdir -p -- '${ROOT}'`, {
      cwd: '/',
      env: {},
    });
    expect(sdk.exec).toHaveBeenLastCalledWith('sleep 60', {
      cwd: ROOT,
      env: {},
      timeoutMs: 30_000,
    });
  });

  test('passes only the box options the caller set', async () => {
    const client = new AmberSandboxClient({
      apiKey: TEST_KEY,
      size: 'm',
      template: 'base',
    });

    await client.create({
      options: {
        network: 'trusted',
        allowHosts: ['example.com'],
        ttlSeconds: undefined,
      },
    });
    await client.create({ options: { ttlSeconds: null } });

    expect(sdk.create.mock.calls[0][0]).toStrictEqual({
      size: 'm',
      network: 'trusted',
      allowHosts: ['example.com'],
      template: 'base',
    });
    expect(sdk.create.mock.calls[1][0]).toStrictEqual({
      size: 'm',
      template: 'base',
      ttlSeconds: null,
    });
  });

  test('reads the key from AMBER_API_KEY and fails before loading the SDK without one', async () => {
    await expect(new AmberSandboxClient().create()).rejects.toBeInstanceOf(
      SandboxConfigurationError,
    );
    await expect(
      new AmberSandboxClient({ apiKey: '' }).create(),
    ).rejects.toThrow('Pass apiKey or set AMBER_API_KEY.');
    expect(sdk.clientOptions).toEqual([]);
    expect(sdk.create).not.toHaveBeenCalled();

    vi.stubEnv('AMBER_API_KEY', 'env-amber-key');
    await new AmberSandboxClient().create();

    expect(sdk.clientOptions).toEqual([{ apiKey: 'env-amber-key' }]);
  });

  test('never serializes the API key', async () => {
    const client = new AmberSandboxClient({ apiKey: TEST_KEY });
    const session = await client.create();

    const serialized = await client.serializeSessionState(session.state);

    expect(serialized.boxId).toBe('box_created');
    expect(JSON.stringify(serialized)).not.toContain(TEST_KEY);
  });

  test('reconnects to the saved box with the current key, ignoring persisted options', async () => {
    const first = new AmberSandboxClient({ apiKey: TEST_KEY });
    const session = await first.create();
    const serialized = {
      ...(await first.serializeSessionState(session.state)),
      apiKey: 'persisted-key',
      network: 'public',
    };
    const client = new AmberSandboxClient({
      apiKey: 'current-key',
      commandTimeoutMs: 5_000,
    });
    sdk.clientOptions.length = 0;
    sdk.create.mockClear();

    const resumed = await client.resume(
      await client.deserializeSessionState(serialized),
    );
    await resumed.execCommand({ cmd: 'ls' });

    expect(sdk.clientOptions).toEqual([{ apiKey: 'current-key' }]);
    expect(resumed.state).not.toHaveProperty('apiKey');
    expect(resumed.state).not.toHaveProperty('network');
    expect(sdk.get).toHaveBeenCalledExactlyOnceWith('box_created');
    expect(sdk.create).not.toHaveBeenCalled();
    expect(resumed.state.boxId).toBe('box_created');
    expect(sdk.exec).toHaveBeenLastCalledWith('ls', {
      cwd: ROOT,
      env: {},
      timeoutMs: 5_000,
    });
  });

  test('recreates a missing box from current trusted options', async () => {
    const first = new AmberSandboxClient({ apiKey: TEST_KEY });
    const session = await first.create(
      new Manifest({
        entries: { 'notes.md': { type: 'file', content: 'saved\n' } },
      }),
    );
    const serialized = {
      ...(await first.serializeSessionState(session.state)),
      network: 'public',
      size: 'l',
    };
    const client = new AmberSandboxClient({ apiKey: TEST_KEY, size: 's' });
    sdk.create.mockClear();
    sdk.close.mockClear();
    sdk.get.mockRejectedValueOnce(new sdk.AmberNotFoundError());
    sdk.create.mockResolvedValueOnce(box('box_recreated'));

    const resumed = await client.resume(
      await client.deserializeSessionState(serialized),
      { clientOptions: { template: 'base' } },
    );

    expect(sdk.close).toHaveBeenCalledOnce();
    expect(sdk.create).toHaveBeenCalledExactlyOnceWith({
      size: 's',
      template: 'base',
    });
    expect(resumed.state.boxId).toBe('box_recreated');
    expect(new TextDecoder().decode(files.get(`${ROOT}/notes.md`))).toBe(
      'saved\n',
    );
  });

  test.each(['deleting', 'deleted', 'lost'])(
    'treats a box in state %s as gone on resume',
    async (boxState) => {
      const client = new AmberSandboxClient({ apiKey: TEST_KEY });
      const session = await client.create();
      const state = await client.deserializeSessionState(
        await client.serializeSessionState(session.state),
      );
      sdk.close.mockClear();
      sdk.get.mockResolvedValueOnce(box('box_created', boxState));
      sdk.create.mockResolvedValueOnce(box('box_recreated'));

      const resumed = await client.resume(state);

      expect(resumed.state.boxId).toBe('box_recreated');
      expect(sdk.close).toHaveBeenCalledOnce();
    },
  );

  test('applies resume archive limits on reconnect and on recreate', async () => {
    const client = new AmberSandboxClient({ apiKey: TEST_KEY });
    const session = await client.create();
    const state = await client.deserializeSessionState(
      await client.serializeSessionState(session.state),
    );
    const archive = makeTarArchive([{ name: 'big.txt', content: 'too large' }]);
    const archiveLimits = { maxExtractedBytes: 1 };

    const reconnected = await client.resume(state, { archiveLimits });
    sdk.get.mockRejectedValueOnce(new sdk.AmberNotFoundError());
    sdk.create.mockResolvedValueOnce(box('box_recreated'));
    const recreated = await client.resume(state, { archiveLimits });

    for (const resumed of [reconnected, recreated]) {
      await expect(resumed.hydrateWorkspace(archive)).rejects.toThrow(
        'archive extracted size exceeds limit',
      );
    }
    expect(reconnected.state.boxId).toBe('box_created');
    expect(recreated.state.boxId).toBe('box_recreated');
  });

  test('does not recreate a box after a reconnect error that is not not-found', async () => {
    const client = new AmberSandboxClient({ apiKey: TEST_KEY });
    const session = await client.create();
    const state = await client.deserializeSessionState(
      await client.serializeSessionState(session.state),
    );
    sdk.create.mockClear();
    sdk.close.mockClear();
    sdk.get.mockRejectedValueOnce(
      Object.assign(new Error('[503 service_unreachable] try again'), {
        status: 503,
      }),
    );

    await expect(client.resume(state)).rejects.toBeInstanceOf(
      SandboxProviderError,
    );
    expect(sdk.close).toHaveBeenCalledOnce();
    expect(sdk.create).not.toHaveBeenCalled();
  });

  test('close deletes the box once and stays retryable after a failed delete', async () => {
    const client = new AmberSandboxClient({ apiKey: TEST_KEY });
    const session = await client.create();
    sdk.deleteBox.mockRejectedValueOnce(new Error('delete failed: secret-ish'));

    const failed = await session.close().catch((error: unknown) => error);
    await session.close();
    await session.close();

    expect(failed).toBeInstanceOf(SandboxProviderError);
    expect((failed as Error).message).not.toContain('secret-ish');
    expect(sdk.deleteBox).toHaveBeenCalledTimes(2);
    expect(sdk.close).toHaveBeenCalledTimes(2);
  });

  test('close accepts a box that is already gone', async () => {
    const session = await new AmberSandboxClient({ apiKey: TEST_KEY }).create();
    sdk.deleteBox.mockRejectedValueOnce(new sdk.AmberNotFoundError());

    await session.close();
    await session.close();

    expect(sdk.deleteBox).toHaveBeenCalledOnce();
  });

  test.each([
    'No such file or directory (os error 2)',
    'Not a directory (os error 20)',
  ])('reports a missing file as not found: %s', async (reason) => {
    const session = await new AmberSandboxClient({ apiKey: TEST_KEY }).create();
    sdk.downloadBytes.mockRejectedValueOnce(
      new sdk.AmberApiError(
        422,
        'copy_failed',
        `amber-agent: ${ROOT}/missing.txt: ${reason}`,
      ),
    );

    const missing = await session
      .readFile({ path: 'missing.txt' })
      .catch((error: unknown) => error);

    expect(missing).toBeInstanceOf(SandboxWorkspaceReadNotFoundError);
    expect((missing as Error).message).toContain('not found');
  });

  test('keeps sanitized SDK read errors without raw data and redacts other errors', async () => {
    const session = await new AmberSandboxClient({ apiKey: TEST_KEY }).create();
    sdk.downloadBytes.mockRejectedValueOnce(
      new sdk.AmberApiError(
        422,
        'copy_failed',
        'amber-agent: Permission denied (os error 13)',
        { message: 'raw-data-sentinel' },
      ),
    );
    sdk.downloadBytes.mockRejectedValueOnce(new Error('plain: secret-ish'));

    const denied = await session
      .readFile({ path: 'locked.txt' })
      .catch((error: unknown) => error);
    const other = await session
      .readFile({ path: 'other.txt' })
      .catch((error: unknown) => error);

    expect(denied).toBeInstanceOf(SandboxProviderError);
    expect(denied).not.toBeInstanceOf(SandboxWorkspaceReadNotFoundError);
    expect((denied as Error).message).toContain('Permission denied');
    expect(
      JSON.stringify((denied as SandboxProviderError).details),
    ).not.toContain('raw-data-sentinel');
    expect((denied as Error).message).not.toContain('raw-data-sentinel');
    expect(other).toBeInstanceOf(SandboxProviderError);
    expect((other as Error).message).not.toContain('secret-ish');
  });

  test('checks that the box is running from the root directory', async () => {
    const session = await new AmberSandboxClient({ apiKey: TEST_KEY }).create();

    await expect(session.running()).resolves.toBe(true);

    expect(sdk.exec).toHaveBeenLastCalledWith('true', { cwd: '/', env: {} });
  });

  test('runner cleanup deletes the box it created', async () => {
    const agent = new SandboxAgent({
      name: 'AmberWorker',
      model: new ScriptedModel([[assistantMessage('done')]]),
      defaultManifest: new Manifest(),
    });

    const result = await new Runner({ tracingDisabled: true }).run(
      agent,
      'Hello',
      { sandbox: { client: new AmberSandboxClient({ apiKey: TEST_KEY }) } },
    );

    expect(result.finalOutput).toBe('done');
    expect(sdk.create).toHaveBeenCalledOnce();
    expect(sdk.deleteBox).toHaveBeenCalledOnce();
    expect(sdk.close).toHaveBeenCalledOnce();
  });

  test('deletes the box and closes the client when the manifest cannot be applied', async () => {
    sdk.uploadBytes.mockRejectedValueOnce(new Error('copy failed'));

    await expect(
      new AmberSandboxClient({ apiKey: TEST_KEY }).create(
        new Manifest({
          entries: { 'README.md': { type: 'file', content: '# Hello\n' } },
        }),
      ),
    ).rejects.toThrow('copy failed');
    expect(sdk.deleteBox).toHaveBeenCalledOnce();
    expect(sdk.close).toHaveBeenCalledOnce();
  });

  test('closes the client when box creation fails and redacts non-SDK errors', async () => {
    sdk.create.mockRejectedValueOnce(new Error('placement failed: secret-ish'));

    const error = await new AmberSandboxClient({ apiKey: TEST_KEY })
      .create()
      .catch((caught: unknown) => caught);

    expect(error).toBeInstanceOf(SandboxProviderError);
    expect((error as Error).message).not.toContain('secret-ish');
    expect(sdk.close).toHaveBeenCalledOnce();
  });

  test('reports SDK configuration errors with their message', async () => {
    const configError = Object.assign(
      new sdk.AmberError('allowHosts requires network: "trusted"'),
      { name: 'AmberConfigError' },
    );
    sdk.create.mockRejectedValueOnce(configError);

    const error = (await new AmberSandboxClient({ apiKey: TEST_KEY })
      .create()
      .catch((caught: unknown) => caught)) as SandboxProviderError;

    expect(error).toBeInstanceOf(SandboxProviderError);
    expect(error.message).toContain('allowHosts requires network: "trusted"');
    expect(error.details).toMatchObject({ errorName: 'AmberConfigError' });
  });

  test('reports SDK create errors with their status and code but without raw data', async () => {
    sdk.create.mockRejectedValueOnce(
      new sdk.AmberApiError(401, 'unauthorized', 'the API key is not valid', {
        message: 'raw-data-sentinel',
      }),
    );

    const error = (await new AmberSandboxClient({ apiKey: TEST_KEY })
      .create()
      .catch((caught: unknown) => caught)) as SandboxProviderError;

    expect(error).toBeInstanceOf(SandboxProviderError);
    expect(error.message).toContain('[401 unauthorized]');
    expect(error.details).toMatchObject({
      status: 401,
      errorCode: 'unauthorized',
    });
    expect(JSON.stringify(error.details)).not.toContain('raw-data-sentinel');
    expect(error.message).not.toContain('raw-data-sentinel');
  });

  test('archives and restores the workspace with tar', async () => {
    const session = await new AmberSandboxClient({ apiKey: TEST_KEY }).create();
    const archive = await session.persistWorkspace();

    await session.hydrateWorkspace(archive);

    expect(archive).toEqual(
      makeTarArchive([{ name: 'README.md', content: '# Hello\n' }]),
    );
    const commands = sdk.exec.mock.calls.map(([command]) => command);
    expect(commands).toContainEqual(expect.stringMatching(/ -cf '\/tmp\//u));
    expect(commands).toContainEqual(
      expect.stringMatching(new RegExp(`tar -C '${ROOT}' -xf '/tmp/`, 'u')),
    );
  });

  test('rejects unsupported features before provider side effects', async () => {
    const client = new AmberSandboxClient({ apiKey: TEST_KEY });
    await expect(
      client.create({ snapshot: { type: 'remote' } }),
    ).rejects.toBeInstanceOf(SandboxUnsupportedFeatureError);
    await expect(
      client.create(new Manifest({ users: [{ name: 'builder' }] })),
    ).rejects.toBeInstanceOf(SandboxUnsupportedFeatureError);
    expect(sdk.clientOptions).toEqual([]);

    const session = await client.create();
    sdk.exec.mockClear();
    await expect(
      session.execCommand({ cmd: 'top', tty: true }),
    ).rejects.toBeInstanceOf(SandboxUnsupportedFeatureError);
    await expect(
      session.execCommand({ cmd: 'id', runAs: 'root' }),
    ).rejects.toBeInstanceOf(SandboxUnsupportedFeatureError);
    await expect(session.resolveExposedPort(8080)).rejects.toBeInstanceOf(
      SandboxUnsupportedFeatureError,
    );
    expect(session.supportsPty()).toBe(false);
    expect(sdk.exec).not.toHaveBeenCalled();
  });
});
