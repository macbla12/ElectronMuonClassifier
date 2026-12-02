// ============================================================================
//  TestingMacro.C  -  J/psi lepton pair selection + e/mu/pi classification
//  Run:  root -l -b -q 'TestingMacro.C+'
//  ONNX: classes 0=Electron, 1=Muon, 2=Pion; output "probabilities" (N,3)
// ============================================================================

#include <onnxruntime_cxx_api.h>

#include <TChain.h>
#include <TDirectory.h>
#include <TError.h>
#include <TFile.h>
#include <TH1D.h>
#include <TProfile.h>
#include <TLorentzVector.h>
#include <TMath.h>
#include <TROOT.h>
#include <TTreeReader.h>
#include <TTreeReaderArray.h>
#include <TVector2.h>

#include <array>
#include <cmath>
#include <iostream>
#include <string>

// ----------------------------------------------------------------------------
//  Configuration
// ----------------------------------------------------------------------------
namespace cfg {
constexpr double kMuonMass      = 0.1056583755;  // GeV
constexpr double kMaxAbsEta     = 2.5;
constexpr double kMinTrackPt    = 1.0;           // GeV
constexpr double kMaxD0         = 1.0;
constexpr double kMaxPairPt     = 0.2;           // GeV
constexpr double kMinPairMass   = 2.0;           // GeV
constexpr double kMaxPairMass   = 3.5;           // GeV
constexpr double kConeDR        = 0.8;
constexpr float  kClassCut      = 0.5f;          // min. mean probability of the winner
constexpr double kMaxClusterEta = 4.9;
constexpr double kMinClusterPt  = 0.1;           // GeV
constexpr int    kPrintEvery    = 200000;
}  // namespace cfg

enum Species { kElectron = 0, kMuon = 1, kPion = 2 };
constexpr int kNSpecies = 3;
const char* const kNames[kNSpecies] = {"electron", "muon", "pion"};
using Probs = std::array<float, kNSpecies>;   // {P(e), P(mu), P(pi)}

// f_pion values; f_e = (1-f_pi)/4, f_mu = 3*f_e
constexpr int kNF = 4;
const double kFPion[kNF] = {0.05, 0.10, 0.15, 0.20};

// D = ln( p_signal / (f_a * p_a + f_b * p_b) )
double Discr(const Probs& p, int sig, double fPi)
{
   const double fE = (1. - fPi) / 4., fMu = 3. * fE;
   const double fr[kNSpecies] = {fE, fMu, fPi};
   double den = 0;
   for (int k = 0; k < kNSpecies; ++k) if (k != sig) den += fr[k] * p[k];
   const double eps = 1e-9;
   return std::log((p[sig] + eps) / (den + eps));
}

// ----------------------------------------------------------------------------
//  Topocluster variables
// ----------------------------------------------------------------------------
struct ClusterVars {
   bool  found = false;
   int   nMatched = 0;
   float pt = 0, f = -1, emProb = -1, lambda = -1, lambda2 = -1, r2 = -1;
};

// ----------------------------------------------------------------------------
//  ONNX session wrapper (e/mu/pi classifier)
// ----------------------------------------------------------------------------
class RFClassifier {
public:
   explicit RFClassifier(const char* path) : fEnv(ORT_LOGGING_LEVEL_WARNING, "rf"), fSession(nullptr)
   {
      Ort::SessionOptions opts;
      opts.SetIntraOpNumThreads(1);
      fSession = Ort::Session(fEnv, path, opts);

      Ort::AllocatorWithDefaultOptions alloc;
      fInputName = fSession.GetInputNameAllocated(0, alloc).get();
   }

   // Returns {P(electron), P(muon), P(pion)}
   Probs Predict(std::array<float, 7>& x)
   {
      auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
      std::array<int64_t, 2> shape{1, 7};
      Ort::Value input = Ort::Value::CreateTensor<float>(mem, x.data(), x.size(), shape.data(), shape.size());

      const char* inNames[]  = {fInputName.c_str()};
      const char* outNames[] = {"label", "probabilities"};
      auto out = fSession.Run(Ort::RunOptions{nullptr}, inNames, &input, 1, outNames, 2);
      const float* p = out[1].GetTensorMutableData<float>();
      return {p[0], p[1], p[2]};
   }

private:
   Ort::Env     fEnv;
   Ort::Session fSession;
   std::string  fInputName;
};

// ----------------------------------------------------------------------------
//  Main
// ----------------------------------------------------------------------------
void TestingMacro()
{
   const std::string name = "TrueData"; const std::string inputFile = "../Data/data23_2trk_moreTCvars.root";
   //const std::string name = "MC_ee";   const std::string inputFile = "../Data/mc_jpsi_ee.root";
   //const std::string name = "MC_mumu"; const std::string inputFile = "../Data/mc_jpsi_mumu.root";
   gROOT->SetBatch(kTRUE);
   gErrorIgnoreLevel = kError;

   TFile histFile(Form("Plots/TestingControl/Histograms%s.root", name.c_str()), "RECREATE");

   // ---------------- Histograms (created one after another) ----------------
   TDirectory* dCut = histFile.mkdir("cutflow");  dCut->cd();
   const char* cutNames[] = {"All events", "Trigger", "2 tracks", "Opposite charge",
                             "Pair pT", "Pair mass", "Classified"};
   const int nCuts = 7;
   TH1D* hCut = new TH1D("cutflow", "Cutflow;;Events", nCuts, 0, nCuts);
   for (int b = 0; b < nCuts; ++b) hCut->GetXaxis()->SetBinLabel(b + 1, cutNames[b]);

   histFile.mkdir("kinematics")->cd();
   TH1D* hPairPt    = new TH1D("pair_pt",      "Pair p_{T}",                  50, 0, 0.5);
   TH1D* hPairY     = new TH1D("pair_y",       "Pair rapidity",               50, -3, 3);
   TH1D* hPairMass  = new TH1D("pair_mass",    "Pair mass",                   50, 2.5, 3.5);
   TH1D* hDeltaPhi  = new TH1D("deltaPhi",     "#Delta#phi [deg]",            40, 160, 180);
   TH1D* hYAmbig    = new TH1D("y_ambiguous",  "Pair rapidity, max P < cut",  50, -3, 3);

   histFile.mkdir("classifier")->cd();
   TH1D* hResp[kNSpecies];       // single-track P(k)
   TH1D* hRespMean[kNSpecies];   // pair-mean P(k), classified pairs only
   for (int k = 0; k < kNSpecies; ++k) {
      hResp[k]     = new TH1D(Form("resp_%s", kNames[k]),     Form("Single-track P(%s)", kNames[k]), 50, 0, 1);
      hRespMean[k] = new TH1D(Form("respMean_%s", kNames[k]), Form("Pair-mean P(%s)", kNames[k]),    50, 0, 1);
   }
   TH1D* hMaxProb = new TH1D("maxProb", "Max mean probability;P_{max};Pairs", 50, 0.3, 1.0);
   TH1D* hWinner  = new TH1D("winner",  "Winning class;;Pairs", kNSpecies + 1, 0, kNSpecies + 1);
   for (int k = 0; k < kNSpecies; ++k) hWinner->GetXaxis()->SetBinLabel(k + 1, kNames[k]);
   hWinner->GetXaxis()->SetBinLabel(kNSpecies + 1, "Ambiguous");

   histFile.mkdir("discriminants")->cd();
   TH1D *hDmuTrack[kNF], *hDeTrack[kNF], *hDmuPair[kNF], *hDePair[kNF];
   for (int j = 0; j < kNF; ++j) {
      const double fp = kFPion[j];
      hDmuTrack[j] = new TH1D(Form("Dmu_track_fpi%.2f", fp), Form("D_{#mu}, f_{#pi}=%.2f;D;Tracks", fp), 100, -6, 6);
      hDeTrack[j]  = new TH1D(Form("De_track_fpi%.2f",  fp), Form("D_{e}, f_{#pi}=%.2f;D;Tracks",  fp), 100, -6, 6);
      hDmuPair[j]  = new TH1D(Form("Dmu_pair_fpi%.2f",  fp), Form("D_{#mu} (pair mean P), f_{#pi}=%.2f;D;Pairs", fp), 100, -6, 6);
      hDePair[j]   = new TH1D(Form("De_pair_fpi%.2f",   fp), Form("D_{e} (pair mean P), f_{#pi}=%.2f;D;Pairs",  fp), 100, -6, 6);
   }
   TH1D* hDiscriminant       = new TH1D("discriminant",      "Discriminant = P(mu) - P(e);P(mu)-P(e);Tracks", 100, -1, 1);
   TH1D* hDiscriminantMean   = new TH1D("discriminant_mean", "Discriminant mean = P(mu) - P(e);P(mu)-P(e);Tracks", 100, -1, 1);

   TDirectory* dEff = histFile.mkdir("efficiency");  dEff->cd();
   TH1D* hNumPt  = new TH1D("num_pt",  "Tracks with topocluster;p_{T} [GeV]", 40, 1.0, 1.8);
   TH1D* hDenPt  = new TH1D("den_pt",  "All tracks;p_{T} [GeV]",              40, 1.0, 1.8);
   TH1D* hNumEta = new TH1D("num_eta", "Tracks with topocluster;#eta",        50, -3, 3);
   TH1D* hDenEta = new TH1D("den_eta", "All tracks;#eta",                     50, -3, 3);

   histFile.mkdir("matching")->cd();
   TH1D* hDR       = new TH1D("dR",       "#DeltaR(track, cluster);#DeltaR", 120, 0, 6);
   TH1D* hNMatched = new TH1D("nMatched", "Matched clusters per track",      15, -0.5, 14.5);

   // cluster variables: set 0..2 = classified species, set 3 = all tracks
   const char* cluSet[4] = {"electron", "muon", "pion", "all"};
   const int kAll = 3;
   TH1D* hClu[4][6];   // pt, f, emProb, lambda, lambda2, radius
   for (int s = 0; s < 4; ++s) {
      histFile.mkdir(Form("clusters_%s", cluSet[s]))->cd();
      hClu[s][0] = new TH1D("pt",      "Cluster p_{T}",              100, 0, 3.5);
      hClu[s][1] = new TH1D("f",       "F = p_{T}^{cl}/p_{T}^{trk}", 100, 0, 4);
      hClu[s][2] = new TH1D("emProb",  "EM probability",             40, -0.1, 1.1);
      hClu[s][3] = new TH1D("lambda",  "Lambda",                     40, 0, 4);
      hClu[s][4] = new TH1D("lambda2", "Lambda2",                    40, 0, 600);
      hClu[s][5] = new TH1D("radius",  "Radius",                     40, 0, 100);
   }

   // per-species track / pair histograms
   TH1D *hEta[kNSpecies], *hPt[kNSpecies], *hPhi[kNSpecies], *hD0[kNSpecies], *hDimass[kNSpecies];
   for (int k = 0; k < kNSpecies; ++k) {
      histFile.mkdir(kNames[k])->cd();
      hEta[k]    = new TH1D("eta",    Form("%s #eta", kNames[k]),  50, -3, 3);
      hPt[k]     = new TH1D("pt",     Form("%s p_{T}", kNames[k]), 50, 0, 2.8);
      hPhi[k]    = new TH1D("phi",    Form("%s #phi", kNames[k]),  30, -TMath::Pi(), TMath::Pi());
      hD0[k]     = new TH1D("d0",     "Track d_{0}",               100, -cfg::kMaxD0, cfg::kMaxD0);
      hDimass[k] = new TH1D("dimass", "Pair mass (#mu mass hypothesis)", 50, 2.0, 3.5);
   }

   histFile.mkdir("rapidity")->cd();
   TProfile* pY[kNSpecies];   // <P(k)> vs pair rapidity
   for (int k = 0; k < kNSpecies; ++k)
      pY[k] = new TProfile(Form("profY_%s", kNames[k]), Form(";y_{pair};<P(%s)>", kNames[k]), 24, -3, 3);

   // ---------------- Classifier ----------------
   //RFClassifier classifier("../ONNX/RFMuonElectronPion.onnx");
   RFClassifier classifier("../ONNX/XGBMuonElectronPion.onnx");

   // ---------------- Input ----------------
   TChain chain("G2TauTree");
   chain.Add(inputFile.c_str());
   TTreeReader reader(&chain);

   TTreeReaderArray<bool>  TriggerPass(reader, "passed_HLT_mb_excl_1trk5_pt1_hi_FgapAC5_L1TRT_VTE20");
   TTreeReaderArray<float> TrackEta   (reader, "track_eta");
   TTreeReaderArray<float> TrackPhi   (reader, "track_phi");
   TTreeReaderArray<float> TrackPt    (reader, "track_pt");
   TTreeReaderArray<float> TrackD0    (reader, "track_d0");
   TTreeReaderArray<int>   TrackCharge(reader, "track_charge");
   TTreeReaderArray<bool>  TrackLoose (reader, "track_is_LoosePrimary");

   TTreeReaderArray<float> TopoEta    (reader, "topo_cluster_eta");
   TTreeReaderArray<float> TopoPhi    (reader, "topo_cluster_phi");
   TTreeReaderArray<float> TopoPt     (reader, "topo_cluster_pt");
   TTreeReaderArray<float> TopoLambda (reader, "topo_cluster_lambda");
   TTreeReaderArray<float> TopoLambda2(reader, "topo_cluster_lambda2");
   TTreeReaderArray<float> TopoR2     (reader, "topo_cluster_r2");
   TTreeReaderArray<float> TopoEMProb (reader, "topo_cluster_EM_prob");

   // Highest-pT topocluster within dR < kConeDR
   auto matchCluster = [&](const TLorentzVector& p) {
      ClusterVars c;
      int best = -1;
      for (int t = 0; t < int(TopoPt.GetSize()); ++t) {
         if (std::fabs(TopoEta[t]) >= cfg::kMaxClusterEta || TopoPt[t] <= cfg::kMinClusterPt) continue;
         const double dR = std::hypot(p.Eta() - TopoEta[t], TVector2::Phi_mpi_pi(p.Phi() - TopoPhi[t]));
         hDR->Fill(dR);
         if (dR >= cfg::kConeDR) continue;
         ++c.nMatched;
         if (TopoPt[t] > c.pt) { c.pt = TopoPt[t]; best = t; }
      }
      hNMatched->Fill(c.nMatched);
      if (best >= 0) {
         c.found   = true;
         c.f       = TopoPt[best] / p.Perp();
         c.emProb  = TopoEMProb[best];
         c.lambda  = TopoLambda[best];
         c.lambda2 = TopoLambda2[best];
         c.r2      = TopoR2[best];
      }
      return c;
   };

   auto fillCluster = [&](int set, const ClusterVars& c) {
      if (!c.found) return;
      hClu[set][0]->Fill(c.pt);
      hClu[set][1]->Fill(c.f);
      hClu[set][2]->Fill(c.emProb);
      hClu[set][3]->Fill(c.lambda  / 1000);
      hClu[set][4]->Fill(c.lambda2 / 1000);
      hClu[set][5]->Fill(c.r2      / 1000);
   };

   // ---------------- Event loop ----------------
   long eventID = 0, nTracks = 0, nWithCluster = 0, nAmbiguous = 0;
   long pairCount[kNSpecies] = {0, 0, 0};

   while (reader.Next()) {
      if (eventID % cfg::kPrintEvery == 0) std::cout << "Processing " << eventID << " event..." << std::endl;
      ++eventID;
      hCut->Fill(0);

      if (!TriggerPass[0]) continue;
      hCut->Fill(1);

      // exactly 2 selected tracks
      int idx[2] = {-1, -1}, nSel = 0;
      for (int i = 0; i < int(TrackPt.GetSize()); ++i) {
         if (std::fabs(TrackEta[i]) >= cfg::kMaxAbsEta || TrackPt[i] <= cfg::kMinTrackPt) continue;
         if (std::fabs(TrackD0[i]) >= cfg::kMaxD0 || !TrackLoose[i]) continue;
         if (nSel < 2) idx[nSel] = i;
         ++nSel;
      }
      if (nSel != 2) continue;
      hCut->Fill(2);

      if (TrackCharge[idx[0]] == TrackCharge[idx[1]]) continue;
      hCut->Fill(3);

      TLorentzVector trk[2];
      for (int i = 0; i < 2; ++i)
         trk[i].SetPtEtaPhiM(TrackPt[idx[i]], TrackEta[idx[i]], TrackPhi[idx[i]], cfg::kMuonMass);

      const TLorentzVector pair = trk[0] + trk[1];
      hPairPt->Fill(pair.Perp());
      if (pair.Perp() >= cfg::kMaxPairPt) continue;
      hCut->Fill(4);
      if (pair.M() >= cfg::kMaxPairMass || pair.M() < cfg::kMinPairMass) continue;
      hCut->Fill(5);

      const double y = pair.Rapidity();
      hPairY->Fill(y);
      hPairMass->Fill(pair.M());
      hDeltaPhi->Fill(std::fabs(TVector2::Phi_mpi_pi(trk[0].Phi() - trk[1].Phi())) * TMath::RadToDeg());

      // ---- classify each track ----
      ClusterVars cl[2];
      Probs meanP{0, 0, 0};
      int nFound = 0;
      double distrc = 0;

      for (int i = 0; i < 2; ++i) {
         ++nTracks;
         cl[i] = matchCluster(trk[i]);
         hDenPt->Fill(trk[i].Pt());
         hDenEta->Fill(trk[i].Eta());
         fillCluster(kAll, cl[i]);
         if (!cl[i].found) continue;

         ++nWithCluster;
         hNumPt->Fill(trk[i].Pt());
         hNumEta->Fill(trk[i].Eta());

         std::array<float, 7> x = {cl[i].f, cl[i].emProb, cl[i].lambda, cl[i].lambda2, cl[i].r2,
                                   float(trk[i].Eta()), float(trk[i].Pt())};
         const Probs p = classifier.Predict(x);
         hDiscriminant->Fill(p[kMuon] - p[kElectron]);
         distrc += p[kMuon] - p[kElectron];
         ++nFound;

         for (int k = 0; k < kNSpecies; ++k) {
            hResp[k]->Fill(p[k]);
            meanP[k] += p[k];
         }
         for (int j = 0; j < kNF; ++j) {
            hDmuTrack[j]->Fill(Discr(p, kMuon,     kFPion[j]));
            hDeTrack[j]->Fill(Discr(p, kElectron, kFPion[j]));
         }
      }
      if (nFound == 0) continue;

      // ---- pair decision: mean probability, class with largest mean P ----
      for (int k = 0; k < kNSpecies; ++k) {
         meanP[k] /= nFound;
         pY[k]->Fill(y, meanP[k]);
      }
      hDiscriminantMean->Fill(meanP[kMuon] - meanP[kElectron]);
      for (int j = 0; j < kNF; ++j) {
         hDmuPair[j]->Fill(Discr(meanP, kMuon,     kFPion[j]));
         hDePair[j]->Fill(Discr(meanP, kElectron, kFPion[j]));
      }

      int best = 0;
      for (int k = 1; k < kNSpecies; ++k) if (meanP[k] > meanP[best]) best = k;
      hMaxProb->Fill(meanP[best]);

      if (meanP[best] <= cfg::kClassCut) {
         ++nAmbiguous;
         hWinner->Fill(kNSpecies);
         hYAmbig->Fill(y);
         continue;
      }
      hWinner->Fill(best);
      hCut->Fill(6);
      ++pairCount[best];

      // ---- histograms for the classified pair ----
      hDimass[best]->Fill(pair.M());
      for (int k = 0; k < kNSpecies; ++k) hRespMean[k]->Fill(meanP[k]);
      for (int i = 0; i < 2; ++i) {
         hEta[best]->Fill(trk[i].Eta());
         hPt[best]->Fill(trk[i].Pt());
         hPhi[best]->Fill(trk[i].Phi());
         hD0[best]->Fill(TrackD0[idx[i]]);
         fillCluster(best, cl[i]);
      }
   }

   // ---------------- Efficiencies ----------------
   TH1D* effPt  = static_cast<TH1D*>(hNumPt->Clone("eff_pt"));
   TH1D* effEta = static_cast<TH1D*>(hNumEta->Clone("eff_eta"));
   effPt->SetDirectory(dEff);
   effEta->SetDirectory(dEff);
   effPt->Divide(hNumPt, hDenPt, 1., 1., "B");
   effEta->Divide(hNumEta, hDenEta, 1., 1., "B");
   effPt->SetTitle("Topocluster efficiency;p_{T} [GeV];Efficiency");
   effEta->SetTitle("Topocluster efficiency;#eta;Efficiency");

   // ---------------- Summary ----------------
   std::cout << "===========================\n"
             << "File: " << name << ", events: " << eventID << "\n"
             << "Tracks: " << nTracks << ", with cluster: " << nWithCluster
             << " (" << (nTracks ? 100. * nWithCluster / nTracks : 0.) << "%)\n"
             << "Ambiguous pairs: " << nAmbiguous << "\n";
   for (int k = 0; k < kNSpecies; ++k) std::cout << "  " << kNames[k] << " pairs: " << pairCount[k] << "\n";
   std::cout << "Cutflow:\n";
   for (int b = 1; b <= nCuts; ++b) {
      const double n = hCut->GetBinContent(b), prev = b > 1 ? hCut->GetBinContent(b - 1) : n;
      std::cout << "  " << cutNames[b - 1] << ": " << n << " (" << (prev > 0 ? 100. * n / prev : 0.) << "%)\n";
   }
   std::cout << "===========================" << std::endl;

   histFile.Write();
   histFile.Close();
}