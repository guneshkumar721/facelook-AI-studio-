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
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.currentBackStackEntryAsState
import androidx.navigation.compose.rememberNavController
import com.example.data.model.ProjectMode
import com.example.ui.screens.CreateStudioScreen
import com.example.ui.screens.DashboardScreen
import com.example.ui.screens.EngineLabScreen
import com.example.ui.screens.LibraryScreen
import com.example.ui.screens.TimelineWorkspaceScreen
import com.example.ui.theme.FaceLookVisionTheme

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
fun FaceLookStudioRoot(viewModel: StudioViewModel = viewModel()) {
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
    val workerJobState by viewModel.workerJobState.collectAsStateWithLifecycle()
    val lastValidation by viewModel.lastExportValidation.collectAsStateWithLifecycle()
    val statusBanner by viewModel.statusBanner.collectAsStateWithLifecycle()
    val isBusy by viewModel.isBusy.collectAsStateWithLifecycle()

    var draftMode by rememberSaveable { mutableStateOf(ProjectMode.TEXT_TO_VIDEO) }
    var draftMinutes by rememberSaveable { mutableIntStateOf(1) }

    val navController = rememberNavController()
    val backStackEntry by navController.currentBackStackEntryAsState()
    val currentRoute = backStackEntry?.destination?.route ?: StudioDestination.DASHBOARD.route
    val snackbarHostState = remember { SnackbarHostState() }

    LaunchedEffect(statusBanner) {
        statusBanner?.let { msg ->
            snackbarHostState.showSnackbar(msg)
            viewModel.clearBanner()
        }
    }

    fun navigateTo(dest: StudioDestination) {
        navController.navigate(dest.route) {
            popUpTo(StudioDestination.DASHBOARD.route) { saveState = true }
            launchSingleTop = true
            restoreState = true
        }
    }

    FaceLookVisionTheme(darkTheme = settings.darkTheme) {
        BoxWithConstraints(modifier = Modifier.fillMaxSize()) {
            val useRail = maxWidth >= 700.dp

            Scaffold(
                contentWindowInsets = WindowInsets.safeDrawing,
                snackbarHost = { SnackbarHost(snackbarHostState) },
                topBar = {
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
                },
                bottomBar = {
                    if (!useRail) {
                        NavigationBar {
                            StudioDestination.entries.forEach { dest ->
                                val selected = currentRoute == dest.route
                                NavigationBarItem(
                                    selected = selected,
                                    onClick = { navigateTo(dest) },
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
                        .padding(innerPadding)
                ) {
                    if (useRail) {
                        NavigationRail {
                            StudioDestination.entries.forEach { dest ->
                                val selected = currentRoute == dest.route
                                NavigationRailItem(
                                    selected = selected,
                                    onClick = { navigateTo(dest) },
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
                                    navigateTo(StudioDestination.CREATE)
                                },
                                onOpenProject = { pid ->
                                    viewModel.selectProject(pid)
                                    navigateTo(StudioDestination.TIMELINE)
                                },
                                onOpenEngineLab = { navigateTo(StudioDestination.ENGINE) }
                            )
                        }
                        composable(StudioDestination.CREATE.route) {
                            CreateStudioScreen(
                                initialMode = draftMode,
                                initialMinutes = draftMinutes,
                                hardwareCaps = hardwareCaps,
                                workerHealth = workerHealth,
                                isBusy = isBusy,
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
                                        onCreated = { navigateTo(StudioDestination.TIMELINE) }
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
                                        onCreated = { navigateTo(StudioDestination.TIMELINE) }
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
                                onStartUnified = { viewModel.startUnifiedFilm(it) },
                                onStartOrResume = { viewModel.startOrResumeSynthesis(it) },
                                onPause = { viewModel.pauseSynthesis() },
                                onCancel = { viewModel.cancelSynthesis() },
                                onRegenerateScene = { pid, scId -> viewModel.startOrResumeSynthesis(pid, scId) },
                                onEditScene = { sc, p, s, cam -> viewModel.updateScene(sc, p, s, cam) },
                                onGenerateVoiceAndSubtitles = { viewModel.generateVoiceAndSubtitles(it) },
                                onRenderFinalMp4 = { viewModel.renderFinalMp4(it) },
                                onRunLearnedWorker = { pid, retry -> viewModel.runLearnedWorkerPipeline(pid, retry) },
                                onGoCreate = { navigateTo(StudioDestination.CREATE) }
                            )
                        }
                        composable(StudioDestination.ENGINE.route) {
                            EngineLabScreen(
                                models = models,
                                trainingJobs = trainingJobs,
                                hardwareCaps = hardwareCaps,
                                settings = settings,
                                workerHealth = workerHealth,
                                isBusy = isBusy,
                                onQueueTrainingJob = { ds, samples, ep -> viewModel.queueTrainingJob(ds, samples, ep) },
                                onSaveWorkerSettings = { url, tok -> viewModel.saveWorkerSettings(url, tok) },
                                onTestWorkerConnection = { viewModel.testWorkerConnection() },
                                onRefreshHardware = { viewModel.refreshTelemetry() },
                                onToggleDarkTheme = { viewModel.toggleDarkTheme(it) }
                            )
                        }
                        composable(StudioDestination.LIBRARY.route) {
                            LibraryScreen(
                                projects = projects,
                                usedStorageBytes = usedStorageBytes,
                                hardwareCaps = hardwareCaps,
                                onOpenProject = { pid ->
                                    viewModel.selectProject(pid)
                                    navigateTo(StudioDestination.TIMELINE)
                                },
                                onDeleteProject = { viewModel.deleteProject(it) },
                                onCleanupTemp = { viewModel.cleanupTempFiles() }
                            )
                        }
                    }
                }
            }
        }
    }
}
