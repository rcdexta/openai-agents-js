import { UserError } from '@openai/agents-core';
import { loadEnv } from '@openai/agents-core/_shims';
import {
  Manifest,
  SandboxConfigurationError,
  SandboxProviderError,
  SandboxUnsupportedFeatureError,
  SandboxWorkspaceReadNotFoundError,
  normalizeSandboxClientCreateArgs,
  type ExposedPortEndpoint,
  type SandboxArchiveLimits,
  type SandboxClient,
  type SandboxClientCreateArgs,
  type SandboxClientOptions,
  type SandboxClientResumeOptions,
  type SandboxConcurrencyLimits,
  type SandboxSessionState,
} from '@openai/agents-core/sandbox';
import {
  assertCoreSnapshotUnsupported,
  assertRemoteSandboxSessionStateCanResume,
  assertSandboxManifestMetadataSupported,
  closeRemoteSessionOnManifestError,
  cloneManifestWithRoot,
  manifestWithMaterializedEnvironmentReferences,
  materializeEnvironment,
  readString,
  rehydrateRemoteSandboxSessionStateValues,
  resolveCreateArchiveLimits,
  serializeRemoteSandboxSessionState,
  shellQuote,
  withProviderError,
  withSandboxSpan,
  RemoteSandboxSessionBase,
  type RemoteSandboxCommandOptions,
  type RemoteSandboxCommandResult,
} from '../shared';

// Local structural types for the parts of @amber-sandbox/sdk 0.1.2 that this
// adapter uses. Replace them with the SDK's own types once the package can be
// installed in this workspace.
type AmberSdkModule = {
  AmberClient: new (options: { apiKey: string }) => AmberSdkClient;
  AmberError: new (...args: never[]) => Error;
  AmberApiError: new (...args: never[]) => Error & {
    readonly status: number;
    readonly code: string;
    readonly apiMessage: string;
    readonly retryable: boolean;
  };
  AmberNotFoundError: new (...args: never[]) => Error;
};

type AmberSdkClient = {
  create(options?: AmberSdkCreateOptions): Promise<AmberSdkSandbox>;
  get(boxId: string): Promise<AmberSdkSandbox>;
  close(): void;
};

type AmberSdkCreateOptions = {
  size?: string;
  network?: AmberSandboxNetwork;
  allowHosts?: readonly string[];
  template?: string;
  ttlSeconds?: number | null;
};

type AmberSdkSandbox = {
  readonly id: string;
  readonly info: { readonly state: string };
  exec(
    cmd: string,
    options?: {
      cwd?: string;
      env?: Record<string, string>;
      timeoutMs?: number;
    },
  ): Promise<AmberSdkExecResult>;
  uploadBytes(remotePath: string, data: Uint8Array | string): Promise<unknown>;
  downloadBytes(remotePath: string): Promise<Uint8Array>;
  delete(): Promise<unknown>;
};

type AmberSdkExecResult = {
  readonly returncode: number;
  readonly stdoutText: string;
  readonly stderrText: string;
};

const PROVIDER_NAME = 'AmberSandboxClient';
const PROVIDER_ID = 'amber';

// Box states that Amber reports for a box that is being removed or no longer
// runs. Resume treats them like a box that is not found.
const GONE_BOX_STATES = new Set(['deleting', 'deleted', 'lost']);

// Amber runs commands as the user `agent`, which has no root and cannot create
// the core default root `/workspace`.
const DEFAULT_WORKSPACE_ROOT = '/home/agent/workspace';

export type AmberSandboxNetwork = 'none' | 'trusted' | 'public';

export interface AmberSandboxClientOptions extends SandboxClientOptions {
  /**
   * Amber API key. When omitted, the client reads `AMBER_API_KEY`. The key is
   * never written to session state.
   */
  apiKey?: string;
  /** Box size, such as `mu`, `s`, `m`, or `l`. Amber's default is `mu`. */
  size?: string;
  /**
   * Box network mode. When omitted, Amber leaves the network unset, which
   * blocks public internet egress.
   */
  network?: AmberSandboxNetwork;
  /** Extra allowed domains. Amber accepts them only with `network: 'trusted'`. */
  allowHosts?: string[];
  /** Amber template name. Amber's default is the template for the box size. */
  template?: string;
  /**
   * Box lease in seconds. Amber deletes the box when the lease ends, and its
   * default lease is 3600 seconds. `null` creates a box without a lease. This
   * client does not renew the lease.
   */
  ttlSeconds?: number | null;
  /**
   * Time limit in milliseconds for each command that the agent runs. When
   * omitted, commands have no time limit, so a command that never exits holds
   * the run until the box lease ends, or indefinitely for a box without a
   * lease. This value is not written to session state. A session resumed from
   * saved state uses the current options; a live session that the runner keeps
   * across an interruption keeps the value it was created with.
   */
  commandTimeoutMs?: number;
  archiveLimits?: SandboxArchiveLimits | null;
}

export interface AmberSandboxSessionState extends SandboxSessionState {
  boxId: string;
  environment: Record<string, string>;
}

export class AmberSandboxSession extends RemoteSandboxSessionBase<AmberSandboxSessionState> {
  private readonly sdk: AmberSdkModule;
  private readonly client: AmberSdkClient;
  private readonly sandbox: AmberSdkSandbox;
  private readonly commandTimeoutMs?: number;
  private closed = false;

  constructor(args: {
    state: AmberSandboxSessionState;
    sdk: AmberSdkModule;
    client: AmberSdkClient;
    sandbox: AmberSdkSandbox;
    commandTimeoutMs?: number;
    concurrencyLimits?: SandboxConcurrencyLimits;
    archiveLimits?: SandboxArchiveLimits | null;
  }) {
    super({
      state: args.state,
      options: {
        providerName: PROVIDER_NAME,
        providerId: PROVIDER_ID,
        concurrencyLimits: args.concurrencyLimits,
        archiveLimits: args.archiveLimits,
      },
    });
    this.sdk = args.sdk;
    this.client = args.client;
    this.sandbox = args.sandbox;
    this.commandTimeoutMs = args.commandTimeoutMs;
  }

  async prepareWorkspaceRoot(): Promise<void> {
    await this.mkdirRemote(this.state.manifest.root);
  }

  override async resolveExposedPort(
    port: number,
  ): Promise<ExposedPortEndpoint> {
    throw new SandboxUnsupportedFeatureError(
      `${PROVIDER_NAME} does not support exposed ports.`,
      {
        provider: PROVIDER_ID,
        feature: 'exposedPorts',
        port,
      },
    );
  }

  async close(): Promise<void> {
    if (this.closed) {
      return;
    }
    await withSandboxSpan(
      'sandbox.stop',
      {
        backend_id: PROVIDER_ID,
        sandbox_id: this.state.boxId,
      },
      async () => {
        try {
          await withAmberProviderError(
            this.sdk,
            'delete sandbox',
            async () => {
              try {
                await this.sandbox.delete();
              } catch (error) {
                // A box that is already gone, for example after its lease
                // ended, needs no further cleanup.
                if (!(error instanceof this.sdk.AmberNotFoundError)) {
                  throw error;
                }
              }
            },
            { boxId: this.state.boxId },
          );
          this.closed = true;
        } finally {
          // A closed SDK client still sends requests, so a failed delete can
          // be retried with another close().
          this.client.close();
        }
      },
    );
  }

  protected override runningWorkdir(): string {
    return '/';
  }

  protected override async runRemoteCommand(
    command: string,
    options: RemoteSandboxCommandOptions,
  ): Promise<RemoteSandboxCommandResult> {
    const timeoutMs =
      options.timeoutMs ??
      (options.kind === 'exec' ? this.commandTimeoutMs : undefined);
    const result = await this.sandbox.exec(command, {
      cwd: options.workdir,
      env: options.environment ?? this.state.environment,
      ...(timeoutMs !== undefined ? { timeoutMs } : {}),
    });
    return {
      status: result.returncode,
      stdout: result.stdoutText,
      stderr: result.stderrText,
    };
  }

  protected override async mkdirRemote(path: string): Promise<void> {
    await this.runCheckedCommand(
      `mkdir -p -- ${shellQuote(path)}`,
      'create directory',
      path,
    );
  }

  protected override async readRemoteText(path: string): Promise<string> {
    return new TextDecoder().decode(await this.readRemoteFile(path));
  }

  protected override async readRemoteFile(path: string): Promise<Uint8Array> {
    const context = { boxId: this.state.boxId, path };
    try {
      return await this.sandbox.downloadBytes(path);
    } catch (error) {
      if (isAmberMissingFileError(this.sdk, error)) {
        throw new SandboxWorkspaceReadNotFoundError(
          `${PROVIDER_NAME} file not found: ${path}`,
          { provider: PROVIDER_ID, ...context },
        );
      }
      return await withAmberProviderError(
        this.sdk,
        'read file',
        async () => {
          throw error;
        },
        context,
      );
    }
  }

  protected override async writeRemoteFile(
    path: string,
    content: string | Uint8Array,
  ): Promise<void> {
    await this.sandbox.uploadBytes(path, content);
  }

  protected override async deleteRemotePath(path: string): Promise<void> {
    await this.runCheckedCommand(
      `rm -f -- ${shellQuote(path)}`,
      'delete path',
      path,
    );
  }

  private async runCheckedCommand(
    command: string,
    operation: string,
    path: string,
  ): Promise<void> {
    const result = await this.runRemoteCommand(command, {
      kind: 'manifest',
      workdir: '/',
    });
    if (result.status !== 0) {
      throw new SandboxProviderError(
        `${PROVIDER_NAME} failed to ${operation} ${path}.`,
        {
          provider: PROVIDER_ID,
          operation,
          boxId: this.state.boxId,
          path,
          status: result.status,
          stderr: result.stderr ?? '',
        },
      );
    }
  }
}

/**
 * Sandbox client for Amber microVM boxes, backed by the optional
 * `@amber-sandbox/sdk` package.
 */
export class AmberSandboxClient implements SandboxClient<
  AmberSandboxClientOptions,
  AmberSandboxSessionState
> {
  readonly backendId = PROVIDER_ID;
  private readonly options: AmberSandboxClientOptions;

  constructor(options: AmberSandboxClientOptions = {}) {
    this.options = options;
  }

  resolveTrustedManifestForResume(manifest: Manifest): Manifest {
    return resolveManifestRoot(manifest);
  }

  async create(
    args?: SandboxClientCreateArgs<AmberSandboxClientOptions> | Manifest,
    manifestOptions?: AmberSandboxClientOptions,
  ): Promise<AmberSandboxSession> {
    const createArgs = normalizeSandboxClientCreateArgs(args, manifestOptions);
    const archiveLimits = resolveCreateArchiveLimits(
      createArgs.archiveLimits,
      createArgs.options?.archiveLimits,
      this.options.archiveLimits,
    );
    assertCoreSnapshotUnsupported(PROVIDER_NAME, createArgs.snapshot);
    const resolvedOptions = { ...this.options, ...createArgs.options };
    const manifest = resolveManifestRoot(createArgs.manifest);
    assertSandboxManifestMetadataSupported(PROVIDER_NAME, manifest);
    const apiKey = resolveAmberApiKey(resolvedOptions);

    return await withSandboxSpan(
      'sandbox.start',
      {
        backend_id: this.backendId,
      },
      async () => {
        const environment = await materializeEnvironment(manifest);
        const sdk = await loadAmberSdk();
        const client = new sdk.AmberClient({ apiKey });
        let sandbox: AmberSdkSandbox;
        try {
          sandbox = await withAmberProviderError(
            sdk,
            'create sandbox',
            async () =>
              await client.create(amberCreateOptions(resolvedOptions)),
          );
        } catch (error) {
          client.close();
          throw error;
        }

        const session = new AmberSandboxSession({
          sdk,
          client,
          sandbox,
          commandTimeoutMs: resolvedOptions.commandTimeoutMs,
          concurrencyLimits: createArgs.concurrencyLimits,
          archiveLimits,
          state: {
            manifest,
            boxId: sandbox.id,
            environment,
          },
        });

        try {
          await session.prepareWorkspaceRoot();
          await session.applyManifest(manifest);
        } catch (error) {
          await closeRemoteSessionOnManifestError('Amber', session, error);
        }
        return session;
      },
    );
  }

  async serializeSessionState(
    state: AmberSandboxSessionState,
  ): Promise<Record<string, unknown>> {
    return serializeRemoteSandboxSessionState(state);
  }

  canPersistOwnedSessionState(): boolean {
    // Cleanup deletes owned boxes, so their state cannot be resumed later.
    return false;
  }

  async deserializeSessionState(
    state: Record<string, unknown>,
  ): Promise<AmberSandboxSessionState> {
    const baseState = await rehydrateRemoteSandboxSessionStateValues(state);
    // Keep only the shared base state and the box id. Other persisted fields
    // are untrusted and nothing in this client reads them.
    return {
      ...baseState,
      boxId: readString(state, 'boxId'),
    };
  }

  async resume(
    state: AmberSandboxSessionState,
    options: SandboxClientResumeOptions<AmberSandboxClientOptions> = {},
  ): Promise<AmberSandboxSession> {
    assertRemoteSandboxSessionStateCanResume(state);
    const resolvedOptions = { ...this.options, ...options.clientOptions };
    const archiveLimits = resolveCreateArchiveLimits(
      options.archiveLimits,
      options.clientOptions?.archiveLimits,
      this.options.archiveLimits,
    );
    const apiKey = resolveAmberApiKey(resolvedOptions);
    const sdk = await loadAmberSdk();
    const client = new sdk.AmberClient({ apiKey });
    let sandbox: AmberSdkSandbox | undefined;
    try {
      sandbox = await withAmberProviderError(
        sdk,
        'resume sandbox',
        async () => {
          try {
            const found = await client.get(state.boxId);
            return GONE_BOX_STATES.has(found.info.state) ? undefined : found;
          } catch (error) {
            if (error instanceof sdk.AmberNotFoundError) {
              return undefined;
            }
            throw error;
          }
        },
        { boxId: state.boxId },
      );
    } catch (error) {
      client.close();
      throw error;
    }
    if (sandbox) {
      return new AmberSandboxSession({
        state,
        sdk,
        client,
        sandbox,
        commandTimeoutMs: resolvedOptions.commandTimeoutMs,
        archiveLimits,
      });
    }
    client.close();

    // The box is gone. Recreate it from the current trusted options, never
    // from options found in persisted state.
    const session = await this.create({
      manifest: manifestWithMaterializedEnvironmentReferences(
        state.manifest,
        state.environment,
      ),
      options: options.clientOptions,
      archiveLimits,
    });
    session.state.manifest = state.manifest;
    return session;
  }
}

function resolveAmberApiKey(options: AmberSandboxClientOptions): string {
  const apiKey = options.apiKey || loadEnv().AMBER_API_KEY;
  if (!apiKey) {
    throw new SandboxConfigurationError(
      `${PROVIDER_NAME} requires an Amber API key. Pass apiKey or set AMBER_API_KEY.`,
      {
        provider: PROVIDER_ID,
        feature: 'apiKey',
      },
    );
  }
  return apiKey;
}

function amberCreateOptions(
  options: AmberSandboxClientOptions,
): AmberSdkCreateOptions {
  // Set only the keys the caller set. The SDK treats a ttlSeconds key that
  // holds undefined as a request for a box without a lease.
  const createOptions: AmberSdkCreateOptions = {};
  if (options.size !== undefined) {
    createOptions.size = options.size;
  }
  if (options.network !== undefined) {
    createOptions.network = options.network;
  }
  if (options.allowHosts !== undefined) {
    createOptions.allowHosts = options.allowHosts;
  }
  if (options.template !== undefined) {
    createOptions.template = options.template;
  }
  if (options.ttlSeconds !== undefined) {
    createOptions.ttlSeconds = options.ttlSeconds;
  }
  return createOptions;
}

// The SDK sanitizes its own error messages, so keep them, but never copy the
// raw server `data` payload into error details. Report other errors without
// their details.
async function withAmberProviderError<T>(
  sdk: AmberSdkModule,
  operation: string,
  fn: () => Promise<T>,
  context: Record<string, unknown> = {},
): Promise<T> {
  try {
    return await fn();
  } catch (error) {
    const sdkError = error instanceof sdk.AmberError;
    return await withProviderError(
      PROVIDER_NAME,
      PROVIDER_ID,
      operation,
      async () => {
        throw sdkError ? withoutAmberErrorData(sdk, error) : error;
      },
      context,
      { redactProviderError: !sdkError },
    );
  }
}

function withoutAmberErrorData(sdk: AmberSdkModule, error: Error): Error {
  const copy = new Error(error.message);
  copy.name = error.name;
  if (error instanceof sdk.AmberApiError) {
    Object.assign(copy, {
      status: error.status,
      code: error.code,
      retryable: error.retryable,
    });
  }
  return copy;
}

// Amber reports a copy-out of a missing path as `copy_failed` with the box
// helper's error text, such as "No such file or directory (os error 2)".
function isAmberMissingFileError(sdk: AmberSdkModule, error: unknown): boolean {
  return (
    error instanceof sdk.AmberApiError &&
    error.code === 'copy_failed' &&
    /No such file or directory|\(os error (?:2|20)\)$/u.test(error.apiMessage)
  );
}

function resolveManifestRoot(manifest: Manifest): Manifest {
  if (manifest.root === '/workspace') {
    return cloneManifestWithRoot(manifest, DEFAULT_WORKSPACE_ROOT);
  }
  return manifest;
}

async function loadAmberSdk(): Promise<AmberSdkModule> {
  let sdk: Partial<AmberSdkModule>;
  try {
    // @ts-expect-error The optional SDK is not installed in this workspace yet.
    sdk = await import('@amber-sandbox/sdk');
  } catch (error) {
    throw new UserError(
      `Amber sandbox support requires the optional \`@amber-sandbox/sdk\` package. Install it before using AmberSandboxClient. ${(error as Error).message}`,
    );
  }
  if (
    typeof sdk.AmberClient !== 'function' ||
    typeof sdk.AmberError !== 'function' ||
    typeof sdk.AmberApiError !== 'function' ||
    typeof sdk.AmberNotFoundError !== 'function'
  ) {
    throw new UserError(
      'The installed `@amber-sandbox/sdk` package does not export AmberClient, AmberError, AmberApiError, and AmberNotFoundError.',
    );
  }
  return sdk as AmberSdkModule;
}
