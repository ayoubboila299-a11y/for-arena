-- Replace only the texture for the built-in MTA/GTA SA skin 134 (sbmotr2).
local replicaTXD
addEventHandler("onClientResourceStart", resourceRoot, function()
    replicaTXD = engineLoadTXD("sbmotr2_Replica.txd")
    if not replicaTXD then
        outputDebugString("Replica ID134: failed to load TXD", 1)
        return
    end
    if not engineImportTXD(replicaTXD, 134) then
        outputDebugString("Replica ID134: failed to import TXD", 1)
    end
end)
addEventHandler("onClientResourceStop", resourceRoot, function()
    if replicaTXD then engineRestoreModel(134) end
end)
