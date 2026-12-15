package com.example.ui

import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.AddCircle
import androidx.compose.material.icons.filled.AutoAwesomeMosaic
import androidx.compose.material.icons.filled.FolderCopy
import androidx.compose.material.icons.filled.Home
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.outlined.AddCircleOutline
import androidx.compose.material.icons.outlined.AutoAwesomeMosaic
import androidx.compose.material.icons.outlined.FolderCopy
import androidx.compose.material.icons.outlined.Home
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationRail
import androidx.compose.material3.NavigationRailItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.NavType
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import androidx.navigation.navArgument
import com.example.PendingWorkerPairing
import com.example.data.local.ProjectEntity
import com.example.data.model.ProjectMode
import com.example.data.model.ProjectStatus
import com.example.ui.screens.CreateStudioScreen
import com.example.ui.screens.DashboardScreen
import com.example.ui.screens.EngineLabScreen
import com.example.ui.screens.LibraryScreen
import com.example.ui.screens.TimelineWorkspaceScreen
import com.example.ui.screens.VideoPlayerScreen
import com.example.ui.theme.FaceLookVisionTheme

const val ROUTE_VIDEO_PLAYER = "video_player/{projectId}"

fun videoPlayerRoute(projectId: String): String = "video_player/$projectId"

enum class StudioDestination(
    val route: String,
    val label: String,
    val selectedIcon: ImageVector,
    val unselectedIcon: ImageVector
) {
    DASHBOARD("dashboard", "Studio", Icons.Filled.Home, Icons.Outlined.Home),
    CREATE("create", "Create", Icons.Filled.AddCircle, Icons.Outlined.AddCircleOutline),
    TIMELINE("timeline", "Timeline", Icons.Filled.AutoAwesomeMosaic, Icons.Outlined.AutoAwesomeMosaic),
    ENGINE("engine", "Engine", Icons.Filled.Memory, Icons.Outlined.Memory),
    LIBRARY("library", "Library", Icons.Filled.FolderCopy, Icons.Outlined.FolderCopy)
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun FaceLookStudioRoot(
    viewModel: StudioViewModel = viewModel(),
    pendingWorkerPairing: PendingWorkerPairing? = null,
    onConsumePendingPairing: () -> Unit = {}
) {
    val projects by viewModel.projects.collectAsStateWithLifecycle()
    val jobs by viewModel.recentJobs.collectAsStateWithLifecycle()
    val models by viewModel.models.collectAsStateWithLifecycle()
    val trainingJobs by viewModel.trainingJobs.collectAsStateWithLifecycle()
    val settings by viewModel.settings.collectAsStateWithLifecycle()
    val activeProject by viewModel.activeProject.collectAsStateWithLifecycle()
    val activeScenes by viewModel.activeScenes.collectAsStateWithLifecycle()
    val hardwareCaps by viewModel.hardwareCaps.collectAsStateWithLifecycle()
    val usedStorageBytes by viewModel.usedStorageBytes.collectAsStateWithLifecycle()
    val workerHealth by viewModel.workerHealth.collectAsStateWithLifecycle()
    val workerConnectionError by viewModel.workerConnectionError.collectAsStateWithLifecycle()
    val workerJobState by viewModel.workerJobState.collectAsStateWithLifecycle()
    val lastValidation by viewModel.lastExportValidation.collectAsStateWithLifecycle()
    val photorealisticProof by viewModel.photorealisticProofResult.collectAsStateWithLifecycle()
    val statusBanner by viewModel.statusBanner.collectAsStateWithLifecycle()
    val isBusy by viewModel.isBusy.collectAsStateWithLifecycle()
    val hardwareBenchmarkReport by viewModel.hardwareBenchmarkReport.collectAsStateWithLifecycle()
    val benchmarkProgress by viewModel.benchmarkProgress.collectAsStateWithLifecycle()
    val isBenchmarkRunning by viewModel.isBenchmarkRunning.collectAsStateWithLifecycle()
    val mobileComputeTelemetry by viewModel.mobileComputeTelemetry.collectAsStateWithLifecycle()
    val mobileComputeProfile by viewModel.mobileComputeProfile.collectAsStateWithLifecycle()
    val localQuantizedModels by viewModel.localQuantizedModels.collectAsStateWithLifecycle()
    val lastCooperativeResult by viewModel.lastCooperativeResult.collectAsStateWithLifecycle()
    val lastInferenceComparison by viewModel.lastInferenceComparison.collectAsStateWithLifecycle()

    var draftMode by rememberSaveable { mutableStateOf(ProjectMode.TEXT_TO_VIDEO) }
    var draftMinutes by rememberSaveable { mutableIntStateOf(1) }
    var isPlayerFullscreen by rememberSaveable { mutableStateOf(false) }
    var engineTabIndex by rememberSaveable { mutableIntStateOf(0) }

    val navController = rememberNavController()
    val backStackEntry by navController.currentBackStackEntryAsState()
    val currentRoute = backStackEntry?.destination?.route ?: StudioDestination.DASHBOARD.route
    val isOnVideoPlayer = currentRoute == ROUTE_VIDEO_PLAYER
    val snackbarHostState = remember { SnackbarHostState() }

    LaunchedEffect(currentRoute) {
        if (!isOnVideoPlayer && isPlayerFullscreen) {
            isPlayerFullscreen = false
        }
        if (currentRoute == StudioDestination.CREATE.route || currentRoute == StudioDestination.ENGINE.route) {
            viewModel.refreshWorkerHealthIfConfigured()
        }
    }

    LaunchedEffect(pendingWorkerPairing) {
        pendingWorkerPairing?.let { pair ->
            engineTabIndex = 2
            navController.navigate(StudioDestination.ENGINE.route) {
                popUpTo(StudioDestination.DASHBOARD.route) { saveState = true }
                launchSingleTop = true
                restoreState = true
            }
            viewModel.pairWorkerWithCode(pair.workerUrl, pair.pairingCode)
            onConsumePendingPairing()
        }
    }

    LaunchedEffect(statusBanner) {
        statusBanner?.let { msg ->
            snackbarHostState.showSnackbar(msg)
            viewModel.clearBanner()
        }
    }

    fun navigateToTopTab(dest: StudioDestination) {
        navController.navigate(dest.route) {
            popUpTo(StudioDestination.DASHBOARD.route) { saveState = true }
            launchSingleTop = true
            restoreState = true
        }
    }

    fun openEngineComputeTab() {
        engineTabIndex = 2
        navigateToTopTab(StudioDestination.ENGINE)
    }

    fun openProjectTimeline(projectId: String) {
        viewModel.selectProject(projectId)
        navController.navigate(StudioDestination.TIMELINE.route) {
            launchSingleTop = true
        }
    }

    fun openVideoPlayer(projectId: String) {
        viewModel.selectProject(projectId)
        navController.navigate(videoPlayerRoute(projectId)) {
            launchSingleTop = true
        }
    }

    fun openProofPlayer() {
        navController.navigate(videoPlayerRoute(StudioViewModel.PROOF_PREVIEW_PROJECT_ID)) {
            launchSingleTop = true
        }
    }

    FaceLookVisionTheme(darkTheme = settings.darkTheme) {
        BoxWithConstraints(modifier = Modifier.fillMaxSize()) {
            val useRail = maxWidth >= 700.dp
            val hideChrome = isOnVideoPlayer || isPlayerFullscreen

            Scaffold(
                contentWindowInsets = WindowInsets.safeDrawing,
                snackbarHost = { SnackbarHost(snackbarHostState) },
                topBar = {
                    if (!hideChrome) {
                        TopAppBar(
                            title = {
                                Text(
                                    text = "FaceLook VISION AI",
                                    style = MaterialTheme.typography.titleLarge
                                )
                            },
                            colors = TopAppBarDefaults.topAppBarColors(
                                containerColor = MaterialTheme.colorScheme.background
                            )
                        )
                    }
                },
                bottomBar = {
                    if (!useRail && !hideChrome) {
                        NavigationBar {
                            StudioDestination.entries.forEach { dest ->
                                val selected = currentRoute == dest.route
                                NavigationBarItem(
                                    selected = selected,
                                    onClick = { navigateToTopTab(dest) },
                                    icon = {
                                        Icon(
                                            imageVector = if (selected) dest.selectedIcon else dest.unselectedIcon,
                                            contentDescription = dest.label
                                        )
                                    },
                                    label = { Text(dest.label) },
                                    modifier = Modifier.testTag("nav_${dest.route}")
                                )
                            }
                        }
                    }
                }
            ) { innerPadding ->
                Row(
                    modifier = Modifier
                        .fillMaxSize()
                        .then(if (isPlayerFullscreen) Modifier else Modifier.padding(innerPadding))
                ) {
                    if (useRail && !hideChrome) {
                        NavigationRail {
                            StudioDestination.entries.forEach { dest ->
                                val selected = currentRoute == dest.route
                                NavigationRailItem(
                                    selected = selected,
                                    onClick = { navigateToTopTab(dest) },
                                    icon = {
                                        Icon(
                                            imageVector = if (selected) dest.selectedIcon else dest.unselectedIcon,
                                            contentDescription = dest.label
                                        )
                                    },
                                    label = { Text(dest.label) },
                                    modifier = Modifier.testTag("rail_${dest.route}")
                                )
                            }
                        }
                    }

                    NavHost(
                        navController = navController,
                        startDestination = StudioDestination.DASHBOARD.route,
                        modifier = Modifier.weight(1f)
                    ) {
                        composable(StudioDestination.DASHBOARD.route) {
                            DashboardScreen(
                                projects = projects,
                                hardwareCaps = hardwareCaps,
                                workerConfigured = settings.workerBaseUrl.isNotBlank(),
                                onLaunchCreate = { mode, mins ->
                                    draftMode = mode
                                    draftMinutes = mins
                                    navigateToTopTab(StudioDestination.CREATE)
                                },
                                onOpenProject = ::openProjectTimeline,
                                onOpenVideoPlayer = ::openVideoPlayer,
                                onOpenEngineLab = { navigateToTopTab(StudioDestination.ENGINE) },
                                onOpenEngineCompute = ::openEngineComputeTab
                            )
                        }
                        composable(StudioDestination.CREATE.route) {
                            CreateStudioScreen(
                                initialMode = draftMode,
                                initialMinutes = draftMinutes,
                                hardwareCaps = hardwareCaps,
                                workerHealth = workerHealth,
                                photorealisticProof = photorealisticProof,
                                isBusy = isBusy,
                                onRunActorProof = { p -> viewModel.runShortActorVisualProof(promptOverride = p) },
                                onOpenProofPlayer = ::openProofPlayer,
                                onOpenEngineCompute = ::openEngineComputeTab,
                                onGenerateContinuousFilm = { title, prompt, mode, mins, scDur, res, ar, style, lang, mood, img, cam, fps, grade, ambient ->
                                    viewModel.createAndAutoGenerateFilm(
                                        title = title,
                                        prompt = prompt,
                                        mode = mode,
                                        targetMinutes = mins,
                                        sceneDurationSec = scDur,
                                        resolution = res,
                                        aspectRatio = ar,
                                        visualStyle = style,
                                        voiceLanguage = lang,
                                        musicMood = mood,
                                        referenceImageUri = img,
                                        cameraMotion = cam,
                                        fps = fps,
                                        colorGrade = grade,
                                        ambientSound = ambient,
                                        onCreated = { navigateToTopTab(StudioDestination.TIMELINE) }
                                    )
                                },
                                onCreateStoryboard = { title, prompt, mode, mins, scDur, res, ar, style, lang, mood, img, cam, fps, grade, ambient ->
                                    viewModel.createProjectAndStoryboard(
                                        title = title,
                                        prompt = prompt,
                                        mode = mode,
                                        targetMinutes = mins,
                                        sceneDurationSec = scDur,
                                        resolution = res,
                                        aspectRatio = ar,
                                        visualStyle = style,
                                        voiceLanguage = lang,
                                        musicMood = mood,
                                        referenceImageUri = img,
                                        cameraMotion = cam,
                                        fps = fps,
                                        colorGrade = grade,
                                        ambientSound = ambient,
                                        onCreated = { navigateToTopTab(StudioDestination.TIMELINE) }
                                    )
                                }
                            )
                        }
                        composable(StudioDestination.TIMELINE.route) {
                            TimelineWorkspaceScreen(
                                project = activeProject,
                                scenes = activeScenes,
                                jobs = jobs,
                                isBusy = isBusy,
                                workerConfigured = settings.workerBaseUrl.isNotBlank(),
                                workerJobState = workerJobState,
                                lastValidation = lastValidation,
                                photorealisticProof = photorealisticProof,
                                onRunActorProof = { pid -> viewModel.runShortActorVisualProof(projectId = pid) },
                                onStartUnified = { viewModel.startUnifiedFilm(it) },
                                onStartOrResume = { viewModel.startOrResumeSynthesis(it) },
                                onPause = { viewModel.pauseSynthesis() },
                                onCancel = { viewModel.cancelSynthesis() },
                                onRegenerateScene = { pid, scId -> viewModel.startOrResumeSynthesis(pid, scId) },
                                onEditScene = { sc, p, s, cam -> viewModel.updateScene(sc, p, s, cam) },
                                onGenerateVoiceAndSubtitles = { viewModel.generateVoiceAndSubtitles(it) },
                                onRenderFinalMp4 = { viewModel.renderFinalMp4(it) },
                                onRunLearnedWorker = { pid, retry -> viewModel.runLearnedWorkerPipeline(pid, retry) },
                                onGoCreate = { navigateToTopTab(StudioDestination.CREATE) },
                                onOpenVideoPlayer = ::openVideoPlayer,
                                onOpenProofPlayer = ::openProofPlayer,
                                onOpenEngineCompute = ::openEngineComputeTab
                            )
                        }
                        composable(StudioDestination.ENGINE.route) {
                            EngineLabScreen(
                                models = models,
                                trainingJobs = trainingJobs,
                                hardwareCaps = hardwareCaps,
                                settings = settings,
                                workerHealth = workerHealth,
                                workerConnectionError = workerConnectionError,
                                isBusy = isBusy,
                                onQueueTrainingJob = { ds, samples, ep -> viewModel.queueTrainingJob(ds, samples, ep) },
                                onSaveWorkerSettings = { url, tok -> viewModel.saveWorkerSettings(url, tok) },
                                onTestWorkerConnection = { viewModel.testWorkerConnection() },
                                onSaveAndTestWorkerConnection = { url, tok -> viewModel.saveAndTestWorkerConnection(url, tok) },
                                onPairWithCode = { url, code -> viewModel.pairWorkerWithCode(url, code) },
                                onRotateWorkerToken = { viewModel.rotateWorkerToken() },
                                onRefreshHardware = { viewModel.refreshTelemetry() },
                                onToggleDarkTheme = { viewModel.toggleDarkTheme(it) },
                                selectedTab = engineTabIndex,
                                onSelectTab = { engineTabIndex = it },
                                hardwareBenchmarkReport = hardwareBenchmarkReport,
                                isBenchmarkRunning = isBenchmarkRunning,
                                benchmarkProgress = benchmarkProgress,
                                onRunMobileGpuBenchmark = { viewModel.runMobileGpuBenchmark() },
                                onShowMessage = { viewModel.showMessage(it) },
                                mobileComputeTelemetry = mobileComputeTelemetry,
                                mobileComputeProfile = mobileComputeProfile,
                                localQuantizedModels = localQuantizedModels,
                                lastCooperativeResult = lastCooperativeResult,
                                lastInferenceComparison = lastInferenceComparison,
                                onToggleAutoCompute = { viewModel.setAutoComputeEnabled(it) },
                                onToggleSafeMode = { viewModel.setSafeModeEnabled(it) },
                                onRunLocalAiInference = { modelId -> viewModel.runLocalAiInferenceTest(modelId) },
                                onStopMobileComputeTask = { viewModel.stopMobileComputeTask() },
                                onImportLocalModelUri = { uri -> viewModel.importLocalQuantizedModel(uri) },
                                onRefreshWorkerHealth = { viewModel.refreshWorkerHealthIfConfigured() }
                            )
                        }
                        composable(StudioDestination.LIBRARY.route) {
                            LibraryScreen(
                                projects = projects,
                                usedStorageBytes = usedStorageBytes,
                                hardwareCaps = hardwareCaps,
                                onOpenVideoPlayer = ::openVideoPlayer,
                                onOpenTimeline = ::openProjectTimeline,
                                onRenameProject = { pid, newTitle -> viewModel.renameProject(pid, newTitle) },
                                onExportProjectMp4 = { pid, destUri -> viewModel.exportProjectMp4(pid, destUri) },
                                onDeleteProject = { viewModel.deleteProject(it) },
                                onShowMessage = { viewModel.showMessage(it) },
                                onCleanupTemp = { viewModel.cleanupTempFiles() },
                                workerConfigured = settings.workerBaseUrl.isNotBlank(),
                                onOpenEngineCompute = ::openEngineComputeTab
                            )
                        }
                        composable(
                            route = ROUTE_VIDEO_PLAYER,
                            arguments = listOf(navArgument("projectId") { type = NavType.StringType })
                        ) { entry ->
                            val projectId = entry.arguments?.getString("projectId").orEmpty()
                            val isProofPreview = projectId == StudioViewModel.PROOF_PREVIEW_PROJECT_ID
                            val playerProjectFlow = remember(projectId) { viewModel.observeProjectById(projectId) }
                            val fallbackProject = remember(projects, projectId) {
                                projects.firstOrNull { it.id == projectId }
                            }
                            val observedPlayerProject by playerProjectFlow.collectAsStateWithLifecycle(initialValue = fallbackProject)
                            val playerProject: ProjectEntity? = if (isProofPreview) {
                                val proof = photorealisticProof
                                if (proof != null && proof.proofMp4Path.isNotBlank()) {
                                    val durSec = (if (proof.finalDurationSec > 0f) proof.finalDurationSec else proof.durationSec).toInt().coerceAtLeast(2)
                                    val nowMs = System.currentTimeMillis()
                                    ProjectEntity(
                                        id = StudioViewModel.PROOF_PREVIEW_PROJECT_ID,
                                        title = "2-Second Bollywood Actor Proof",
                                        prompt = proof.message,
                                        mode = ProjectMode.TEXT_TO_VIDEO.id,
                                        targetMinutes = 1,
                                        sceneDurationSec = durSec,
                                        resolutionLabel = proof.nativeResolution.ifBlank { "854x480" },
                                        aspectRatioLabel = "16:9",
                                        visualStyle = "Photorealistic Bollywood Live-Action",
                                        voiceLanguage = "hi",
                                        musicMood = "None",
                                        referenceImageUri = null,
                                        characterBible = proof.modelName,
                                        status = if (proof.verified) ProjectStatus.COMPLETED.id else ProjectStatus.FAILED.id,
                                        completedScenes = if (proof.verified) 1 else 0,
                                        totalScenes = 1,
                                        finalMp4Path = proof.proofMp4Path,
                                        srtPath = null,
                                        voiceAudioPath = null,
                                        errorMessage = if (proof.verified) null else proof.message,
                                        fps = proof.fps.toInt().coerceAtLeast(24),
                                        finalEncodedResolution = proof.nativeResolution,
                                        createdAt = nowMs,
                                        updatedAt = nowMs
                                    )
                                } else null
                            } else {
                                observedPlayerProject
                            }

                            VideoPlayerScreen(
                                project = playerProject,
                                onBack = { navController.popBackStack() },
                                onOpenTimeline = { pid ->
                                    if (pid == StudioViewModel.PROOF_PREVIEW_PROJECT_ID) {
                                        navController.popBackStack()
                                    } else {
                                        openProjectTimeline(pid)
                                    }
                                },
                                onRenameProject = { pid, title -> viewModel.renameProject(pid, title) },
                                onExportProjectMp4 = { pid, destUri -> viewModel.exportProjectMp4(pid, destUri) },
                                onDeleteProject = { pid -> viewModel.deleteProject(pid) },
                                onShowMessage = { viewModel.showMessage(it) },
                                onFullscreenChanged = { full -> isPlayerFullscreen = full }
                            )
                        }
                    }
                }
            }
        }
    }
}
